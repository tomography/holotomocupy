#!/usr/bin/env python
"""Tomo(method='dr1') against the dense float64 reference, value by value.

    PYTHONPATH=../../src python test_dr1.py

The adjoint test in test_rt_binned.py cannot see a wrong global sign or
constant; this compares R itself with radon_matrix.py from the Radon study
(MARCUS env var, default ~/marcus).  The reference detector axis is reversed.
"""
import os
import sys

import numpy as np
import cupy as cp

from holotomocupy.tomo import Tomo

sys.path.insert(0, os.environ.get("MARCUS", "/home/beams2/VNIKITIN/marcus"))
import radon_matrix as rm  # noqa: E402

failed = []
print(f"{'n':>4} {'nd':>4} {'E':>3} {'nfreq':>5} | {'scale':>9} {'resid':>9}")
for n in (12, 16, 20, 32):
    theta = rm.angles(n).astype("float32")
    img = np.random.default_rng(7).random((n, n)) * rm.support_mask(n)
    cl = Tomo(n, 1, theta, 0, method="dr1")
    ref = (rm.radon_matrix("dr1", n, cl.nd) @ rm.from_image(img)
           ).reshape(len(theta), cl.nd)[:, ::-1]
    got = cp.asnumpy(cl.R(cp.asarray(img[None].astype("float32"))))[:, 0].real
    # R carries its own normalisation, so compare up to one positive scalar
    k = float((got * ref).sum() / (ref * ref).sum())
    res = float(np.linalg.norm(got - k * ref) / np.linalg.norm(got))
    # gridding accuracy is eps = 1e-3; a wrong sign or constant gives ~1
    ok = k > 0 and res < 3e-3
    print(f"{n:4d} {cl.nd:4d} {cl.E:3d} {cl.nfreq:5d} | {k:9.6f} {res:9.2e}"
          f"{'' if ok else '   <-- FAIL'}")
    if not ok:
        failed.append(n)

print("\nall checks passed" if not failed else f"\nFAILED at n = {failed}")
sys.exit(1 if failed else 0)
