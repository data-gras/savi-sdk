"""Compare savi.pii_ids check digits with python-stdnum on random numbers.

    pip install python-stdnum
    python scripts/check_ids_against_stdnum.py

Fixed seed, so the figures in docs/personal-data-ids.md reproduce exactly.
"""
import random
import string

from stdnum.au import abn, acn, tfn
from stdnum.in_ import aadhaar, pan

from savi import pii_ids as P

N = 200_000
rng = random.Random(20261210)


def digits(n):
    return "".join(rng.choice(string.digits) for _ in range(n))


def compare(name, make, mine, ref):
    disagree = []
    passed = 0
    for _ in range(N):
        s = make()
        a, b = mine(s), bool(ref(s))
        passed += a
        if a != b:
            disagree.append(s)
    print(f"{name:8} {N} random, pass rate {passed / N:.2%}, disagreements {len(disagree)}"
          + (f", e.g. {disagree[:3]}" if disagree else ""))


compare("ABN", lambda: digits(11), P.abn_valid, abn.is_valid)
compare("ACN", lambda: digits(9), P.acn_valid, acn.is_valid)
compare("TFN", lambda: digits(9), P.tfn_valid, tfn.is_valid)
compare("Aadhaar", lambda: digits(12), P.aadhaar_valid, aadhaar.is_valid)
compare("PAN", lambda: "".join(rng.choice(string.ascii_uppercase) for _ in range(5)) + digits(4)
        + rng.choice(string.ascii_uppercase), P.pan_valid, pan.is_valid)
medicare = sum(P.medicare_valid(digits(10)) for _ in range(N))
print(f"Medicare {N} random, pass rate {medicare / N:.2%} (python-stdnum has no Medicare check)")
