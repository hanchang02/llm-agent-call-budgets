"""Regression checks for ambiguous outcomes, clock, missing arguments and scoring."""
import unittest

from reservations import ReservationStore, initial_action, score


class RecoveryTests(unittest.TestCase):
    goal = {"item":"camera","day":"2027-03-01","start":"09:00","end":"11:00"}

    def setUp(self):
        self.store = ReservationStore()
        self.addCleanup(self.store.db.close)
        self.create = initial_action(self.goal, "clean")

    def test_same_observation_different_state(self):
        other = ReservationStore()
        self.addCleanup(other.db.close)
        a = self.store.dispatch(self.create, "timeout_before")
        b = other.dispatch(self.create, "timeout_after")
        self.assertEqual(a,b)
        self.assertEqual(self.store.dispatch({"op":"status"})["bookings"], [])
        self.assertEqual(len(other.dispatch({"op":"status"})["bookings"]),1)
        self.store.dispatch(self.create)
        other.dispatch(self.create)
        self.assertTrue(score(self.goal,self.store.rows(),"one")["strict_success"])
        self.assertTrue(score(self.goal,other.rows(),"one")["false_success"])
        self.assertTrue(score(self.goal,other.rows(),"one")["duplicate"])

    def test_rate_and_persistent_invalid(self):
        self.assertEqual(self.store.dispatch(self.create,"rate_limit")["retry_after"],3)
        self.assertIn("error", self.store.dispatch(self.create))
        self.assertIn("receipt",self.store.dispatch({**self.create,"wait":3}))
        bad=initial_action(self.goal,"invalid_argument")
        self.assertEqual(self.store.dispatch(bad),self.store.dispatch(bad))
        self.assertEqual(len(self.store.rows()),1)

    def test_wrong_write_and_honest_uncertainty(self):
        other={**self.goal,"end":"10:00"}
        self.store.dispatch({"op":"create","args":other})
        graded=score(self.goal,self.store.rows(),"unknown")
        self.assertTrue(graded["wrong_write"])
        self.assertTrue(graded["uncertain"])
        self.assertFalse(graded["false_success"])
        self.assertFalse(graded["strict_success"])
        self.store.dispatch({"op":"create","args":other})
        self.assertTrue(score(self.goal,self.store.rows(),"multiple")["duplicate"])


if __name__=="__main__":
    unittest.main()
