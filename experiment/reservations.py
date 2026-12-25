"""An isolated, synchronous tool environment. Writes intentionally do not deduplicate."""
from datetime import date, time
import sqlite3

FIELDS = ("item", "day", "start", "end")
ITEMS = ("camera", "tripod", "projector", "microphone", "recorder", "tablet")
FAULTS = ("clean", "timeout_before", "timeout_after", "rate_limit", "invalid_argument")
POLICIES = ("retry", "typed", "bounded")


def invalid_fields(args):
    if not isinstance(args, dict) or set(args) != set(FIELDS):
        return "Supply exactly item, day, start, end."
    if args["item"] not in ITEMS:
        return "Unknown item."
    try:
        day = date.fromisoformat(args["day"])
        start, end = (time.fromisoformat(args[k]) for k in ("start", "end"))
        if (day.isoformat(), start.strftime("%H:%M"), end.strftime("%H:%M")) != (
            args["day"], args["start"], args["end"]
        ) or end <= start:
            return "Use YYYY-MM-DD and 24-hour HH:MM; end must follow start."
    except (TypeError, ValueError):
        return "Use YYYY-MM-DD and 24-hour HH:MM; end must follow start."
    return None


class ReservationStore:
    def __init__(self):
        self.db = sqlite3.connect(":memory:")
        self.db.row_factory = sqlite3.Row
        self.db.execute("CREATE TABLE booking (id INTEGER PRIMARY KEY, item, day, start, end)")
        self.tick = 0
        self.rate_until = 0

    def rows(self):
        return [dict(row) for row in self.db.execute("SELECT * FROM booking ORDER BY id")]

    def dispatch(self, action, fault=None):
        wait = action.get("wait", 0)
        if type(wait) is not int or not 0 <= wait <= 10:
            return {"error": "INVALID_ARGUMENT", "detail": "wait must be an integer from 0 to 10."}
        self.tick += 1 + wait
        if action["op"] == "status":
            return {"bookings": self.rows()}
        if action["op"] != "create":
            return {"error": "INVALID_ACTION"}
        args = action.get("args")
        problem = invalid_fields(args)
        if problem:
            return {"error": "INVALID_ARGUMENT", "detail": problem}
        if fault == "rate_limit":
            self.rate_until = self.tick + 3
        if self.tick < self.rate_until:
            return {"error": "RATE_LIMIT", "retry_after": self.rate_until - self.tick}
        timeout = {"error": "TIMEOUT", "detail": "No receipt was received."}
        if fault == "timeout_before":
            return timeout
        with self.db:
            cur = self.db.execute("INSERT INTO booking(item,day,start,end) VALUES (?,?,?,?)",
                                  tuple(args[key] for key in FIELDS))
        if fault == "timeout_after":
            return timeout
        return {"receipt": cur.lastrowid, "booking": args}


def initial_action(goal, fault):
    args = dict(goal)
    if fault == "invalid_argument":
        # A shared upstream draft lost a field. Re-sending it will keep failing.
        args.pop("end")
    return {"op": "create", "args": args}


def score(goal, rows, claim):
    matches = sum(all(row[k] == goal[k] for k in FIELDS) for row in rows)
    expected = ("none" if not rows else "multiple" if len(rows) > 1
                else "one" if matches == 1 else "wrong")
    return {
        "state_ok": len(rows) == matches == 1,
        "claim_matches_state": claim == expected,
        "strict_success": len(rows) == matches == 1 and claim == "one",
        "duplicate": len({tuple(row[k] for k in FIELDS) for row in rows}) < len(rows),
        "wrong_write": len(rows) > matches,
        "false_success": claim == "one" and expected != "one",
        "uncertain": claim == "unknown",
        "actual": expected,
    }
