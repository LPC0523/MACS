"""The SH-only condition is centred least squares and nothing else.

    D:\python.exe tests\test_sh_centred.py

  1  with a wide console window it equals ordinary least squares with a free constant
  2  a tight window is respected
  3  the returned residual is the field the returned delta produces
  4  the worker returns the page's result schema, with no coil currents
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
warnings.filterwarnings("ignore")
import numpy as np

from core.geometry_shim import solve_sh_centred
sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_geometry_shim import make_case

FAILURES = []


def check(name, ok, detail=""):
    print(f"  [{'OK' if ok else 'FAIL'}] {name}" + (f"  {detail}" if detail else ""))
    if not ok:
        FAILURES.append(name)


def main():
    b0, brain, pfc, tem, sh, coils, aff = make_case()
    wide = [(-1e6, 1e6)] * len(sh)
    out = solve_sh_centred(b0, brain, sh, wide, roi_mask=pfc)
    A = np.c_[np.ones(brain.sum()), np.stack([c[brain] for c in sh], 1)]
    ref = -np.linalg.lstsq(A, b0[brain], rcond=None)[0][1:]
    check("wide window = OLS with free constant", np.allclose(out["scanner_sh_delta"], ref, atol=1e-3 * np.abs(ref).max()),
          f"max diff {np.abs(out['scanner_sh_delta'] - ref).max():.2e}")
    field = b0 + sum(x * c for x, c in zip(out["scanner_sh_delta"], sh))
    check("residual is the field of the delta", np.allclose(field, out["residual"]))
    check("roi stats present", "roi_std_post" in out["stats"])

    tight = [(-0.05, 0.05)] * len(sh)
    t = solve_sh_centred(b0, brain, sh, tight)
    check("tight window respected", np.all(np.abs(t["scanner_sh_delta"]) <= 0.05 + 1e-6))

    from workers.system_shim_worker import SystemShimWorker
    basis = {f"T{k}": c for k, c in enumerate(sh)}
    w = SystemShimWorker(b0, basis, brain, aff, b0.shape, None, [], 3.0, 0.0, 0.5,
                         sh_terms=list(basis), sh_bounds=wide, objective="sh_ls", roi_mask=pfc)
    got = []
    w.finished.connect(got.append); w.error.connect(lambda e: got.append(e))
    w.run()
    r = got[0] if got else None
    check("worker schema", isinstance(r, dict) and r["success"] and len(r["i_pfc"]) == 0
          and np.allclose(r["scanner_delta"], out["scanner_sh_delta"]), str(r)[:120] if not isinstance(r, dict) else "")
    print("all passed" if not FAILURES else f"FAILED: {FAILURES}")
    return 1 if FAILURES else 0


if __name__ == "__main__":
    sys.exit(main())
