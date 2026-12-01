"""The EPI-geometry objective keeps its promises on a synthetic head.

    D:\\python.exe tests\\test_geometry_shim.py

  1  the phase-encode axis is read from the affine, not assumed
  2  the returned vector respects the console window, |i| <= imax and the rest cap
  3  the residual returned is the field the returned vector produces
  4  regional frequency alignment beats the SH-only reference it is held against
  5  a rest budget below the reachable floor is refused, not quietly relaxed
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE.parent))

import numpy as np

warnings.filterwarnings("ignore")

from core.geometry_shim import GeometryShimError, pe_axis_of, solve_geometry_shim

FAILURES = []


def check(name: str, ok: bool, detail: str = ""):
    print(f"  [{'OK' if ok else 'FAIL'}] {name}" + (f"  {detail}" if detail else ""))
    if not ok:
        FAILURES.append(name)


def make_case(seed: int = 0):
    """Ellipsoidal head on a 2 mm LAS grid, a frontal and two lateral regions,
    a field with a frontal hot spot, eight smooth 'harmonics' and six local coils."""
    rng = np.random.default_rng(seed)
    n = (40, 44, 32)
    aff = np.diag([-2.0, 2.0, 2.0, 1.0]); aff[:3, 3] = [40.0, -44.0, -32.0]
    ii = np.stack(np.meshgrid(*[np.arange(k) for k in n], indexing="ij"), -1).astype(float)
    xyz = ii @ aff[:3, :3].T + aff[:3, 3]
    x, y, z = xyz[..., 0], xyz[..., 1], xyz[..., 2]
    brain = (x / 34) ** 2 + (y / 38) ** 2 + (z / 26) ** 2 < 1
    pfc = brain & (y > 18) & (z < 6)
    tem = brain & (np.abs(x) > 18) & (z < -2) & (y < 12) & (y > -20)
    b0 = (120 * np.exp(-((y - 34) ** 2 + (z + 14) ** 2) / 120)
          + 60 * np.exp(-((np.abs(x) - 30) ** 2 + (z + 18) ** 2) / 80)
          + 0.4 * y + rng.normal(0, 2, n))
    r = [x, y, z, x * y / 30, y * z / 30, x * z / 30, (x * x - y * y) / 30, (2 * z * z - x * x - y * y) / 30]
    coils = []
    for cx, cz in ((-20, -14), (0, -14), (20, -14), (-20, 6), (0, 6), (20, 6)):
        d2 = (x - cx) ** 2 + (y - 46) ** 2 + (z - cz) ** 2
        coils.append(400.0 / (1 + d2 / 150.0))
    return b0, brain, pfc, tem, r, np.stack(coils, -1), aff


def main():
    b0, brain, pfc, tem, sh, coils, aff = make_case()
    bounds = [(-3.0, 3.0)] * 8

    check("相位编码轴从 affine 读出（LAS → 轴 1）", pe_axis_of(aff) == 1)
    check("相位编码轴随存储顺序变化（ALS → 轴 0）",
          pe_axis_of(np.array([[0, 2.0, 0, 0], [-2.0, 0, 0, 0], [0, 0, 2.0, 0], [0, 0, 0, 1]])) == 0)

    out = solve_geometry_shim(b0, brain, pfc, tem, sh, coils, aff, bounds, imax=3.0,
                              rest_budget=0.03, epi=(("BOLD", 32.26, 2.2, 0.8),))
    st, xs, xc = out["stats"], out["scanner_sh_delta"], out["coil_currents"]
    lo, hi = np.array(bounds)[:, 0], np.array(bounds)[:, 1]
    check("控制台窗口：下发值在 [lo, hi] 内", bool(np.all(xs >= lo - 1e-6) & np.all(xs <= hi + 1e-6)))
    check("线圈电流 |i| ≤ 3 A", bool(np.all(np.abs(xc) <= 3.0 + 1e-6)), f"max {np.abs(xc).max():.3f}")
    check("其余脑区 RMS 不超过上限", st["violation"] <= 1e-3,
          f"cap {st['rest_cap_hz']:.2f} Hz, violation {st['violation']:.2e}")

    field = b0 + sum(c * m for c, m in zip(xs, sh)) + np.tensordot(coils, xc, axes=([3], [0]))
    check("返回的 residual 就是该解产生的场", float(np.max(np.abs(field - out["residual"]))) < 1e-9)

    check("PFC 频偏比仅 SH 小", abs(st["pfc_offset_post"]) < abs(st["pfc_offset_ref"]),
          f"{st['pfc_offset_ref']:+.1f} → {st['pfc_offset_post']:+.1f} Hz")
    check("PFC 预测位移比仅 SH 小", st["BOLD_pfc_disp_mm_post"] < st["BOLD_pfc_disp_mm_ref"],
          f"{st['BOLD_pfc_disp_mm_ref']:.2f} → {st['BOLD_pfc_disp_mm_post']:.2f} mm")

    try:
        solve_geometry_shim(b0, brain, pfc, tem, sh, coils, aff, bounds, imax=3.0, rest_budget=-0.5)
        check("预算低于可达下限时拒绝求解", False)
    except GeometryShimError:
        check("预算低于可达下限时拒绝求解", True)

    print()
    if FAILURES:
        print(f"FAILED: {', '.join(FAILURES)}")
        return 1
    print("all passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
