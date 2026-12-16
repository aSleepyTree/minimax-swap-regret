"""Offline checks. All run-time scratch space is in a temporary directory."""
import os
import sys
import tempfile
from contextlib import contextmanager
from fractions import Fraction as Q
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent
for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"


@contextmanager
def scratch():
    previous = Path.cwd()
    with tempfile.TemporaryDirectory(prefix="swap-tests-") as directory:
        try:
            os.chdir(directory)
            yield
        finally:
            os.chdir(previous)


def require(ok, name):
    if not ok:
        raise ValueError(name)


def run():
    from probe_minimax import solve
    from probe_tree import probe
    import verify_constants
    import verify_multiscale
    import verify_lower
    import verify_posterior

    print("Mixed full-information swap regret | finite verification")
    verify_constants.run()
    games = [(2,1,1,2),(2,2,2,3),(2,3,3,4),(2,4,12,13),
             (3,1,2,3),(3,2,14,15),(3,3,16,15),(4,2,15,14)]
    for n,t,num,den in games:
        lo,hi = solve(n,t)
        require(lo==hi==Q(num,den), ("game",n,t,lo,hi))
        print(f"Certified LP | N={n} T={t} oblivious={lo} adaptive={hi}")
    trials = [(2,2,2,1,32),(4,2,2,1,32),(4,3,1,1,32),(4,2,3,1,96),
              (4,2,4,-1,128),(4,2,8,-9,256)]
    for b,k,B,num,den in trials:
        gaps = probe(b,k,B)
        require(gaps==(Q(num,den),)*(B*k), ("preliminary tree",b,k,B,gaps))
        print(f"Preliminary fixed mixture | b={b} k={k} B={B} minimum={min(gaps)}")
    print("The last two negative controls are required. The final lower proof uses a different mixture.")
    verify_lower.run()
    verify_multiscale.run()
    verify_posterior.run()
    print("PASS | finite checks only. The general claims depend on the analytic proofs.")


if __name__ == "__main__":
    with scratch():
        run()
