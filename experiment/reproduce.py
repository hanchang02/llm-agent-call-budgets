"""Standard-library entry point. Default = verify, no rewriting. --build refreshes local exports."""
import argparse
import csv
import json
import sys
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from agent import ROOT
import audit
import viewer

def same(src,ref):
    if src.suffix==".csv":
        rd=lambda p:list(csv.reader(p.read_text(encoding="utf-8").splitlines()))
        return rd(src)==rd(ref)
    if src.suffix==".json":
        return json.loads(src.read_text(encoding="utf-8"))==json.loads(ref.read_text(encoding="utf-8"))
    return src.read_text(encoding="utf-8")==ref.read_text(encoding="utf-8")

def main():
    if not __debug__:raise SystemExit("Assertions must be enabled.")
    parser=argparse.ArgumentParser()
    parser.add_argument("--build",action="store_true",help="Update original tables, derived data and viewer.")
    parser.add_argument("--figures",action="store_true",help="Regenerate vector figures with Matplotlib.")
    args=parser.parse_args()
    tests=unittest.defaultTestLoader.discover(str(ROOT),pattern="test_*.py")
    if not unittest.TextTestRunner(verbosity=1).run(tests).wasSuccessful():
        raise SystemExit(1)
    with TemporaryDirectory() as scratch:
        work=ROOT if args.build else Path(scratch)
        result=work/"results"
        subprocess.run([sys.executable,"-B",str(ROOT/"evaluate.py"),"--out",str(result)],check=True)
        table=work/"analysis"
        audit.output(table)
        target=(ROOT.parent if args.build else work)/"A4_Replay.html"
        viewer.build(target)
        if not args.build:
            for folder in (result,table):
                for f in folder.iterdir():
                    if f.is_file():
                        assert same(f,ROOT/folder.name/f.name),f.name
            if (ROOT.parent/target.name).is_file():
                assert same(target,ROOT.parent/target.name),"viewer mismatch"
            print("All generated rows and counts match the delivered files.")
        if args.figures:
            subprocess.run([sys.executable,"-B",str(ROOT/"figures.py")],check=True)
    print("Offline verification complete.")

if __name__=="__main__":
    main()
