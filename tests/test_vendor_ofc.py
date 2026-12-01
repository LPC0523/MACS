"""core.vendor_shim.solve_array_ofc on a synthetic head: the target offset falls, the rest stays within budget."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from core.vendor_shim import solve_array_ofc, VendorShimError  # noqa: E402


def _head(n=40):
    ax = np.arange(n) - n / 2
    X, Y, Z = np.meshgrid(ax, ax, ax, indexing="ij")
    brain = X ** 2 + Y ** 2 + (1.2 * Z) ** 2 < (0.45 * n) ** 2
    target = brain & (Y > 0.25 * n) & (Z < 0)                       # anterior-inferior blob
    aff = np.diag([2.0, 2.0, 2.0, 1.0])                             # RAS: x = L-R, y = A-P (PE), z = S-I
    # field: a smooth global part plus a local bump in the target
    f = 0.5 * X + 0.2 * Z + 120.0 * np.exp(-((X / 6) ** 2 + ((Y - 0.32 * n) / 5) ** 2 + ((Z + 0.15 * n) / 5) ** 2))
    # 6 "channels": smooth bumps near the front of the head, Hz/A
    cen = [(-8, 18, -4), (8, 18, -4), (0, 19, -8), (-12, 14, 2), (12, 14, 2), (0, 16, 6)]
    C = np.stack([40.0 * np.exp(-(((X - a) / 9) ** 2 + ((Y - b) / 9) ** 2 + ((Z - c) / 9) ** 2)) for a, b, c in cen], -1)
    return f, brain, target, C, aff


def test_offset_falls_rest_within_budget():
    f, brain, target, C, aff = _head()
    out = solve_array_ofc(f, brain, target, C, aff, imax=3.0, w_off=0.03, rest_budget=0.03)
    s = out["stats"]
    assert s["status"] == "optimal", s
    assert abs(s["after_target_offset_hz"]) < abs(s["before_target_offset_hz"]), s
    assert s["after_rest_rmse_hz"] <= 1.03 * s["before_rest_rmse_hz"] + 0.5, s
    assert np.all(np.abs(out["coil_currents"]) <= 3.0 + 1e-6)
    r = out["residual"]
    assert np.allclose(r, f + np.tensordot(C, out["coil_currents"], axes=([3], [0])))


def test_more_offset_weight_more_alignment():
    f, brain, target, C, aff = _head()
    lo = solve_array_ofc(f, brain, target, C, aff, w_off=0.0)["stats"]
    hi = solve_array_ofc(f, brain, target, C, aff, w_off=1.0)["stats"]
    assert abs(hi["after_target_offset_hz"]) <= abs(lo["after_target_offset_hz"]) + 1e-6


def test_joint_sh_respects_reset_guard():
    f, brain, target, C, aff = _head()
    n = f.shape[0]
    ax = np.arange(n) - n / 2
    X, Y, Z = np.meshgrid(ax, ax, ax, indexing="ij")
    sh = [X, Y, Z, 2 * Z ** 2 - X ** 2 - Y ** 2, X * Z, Y * Z, X ** 2 - Y ** 2, 2 * X * Y]
    sh = [m / np.abs(m[brain]).max() * 50.0 for m in sh]              # Hz per unit, ~50 Hz at the edge
    bounds = [(-5.0, 5.0)] * len(sh)
    a = solve_array_ofc(f, brain, target, C, aff)["stats"]
    j = solve_array_ofc(f, brain, target, C, aff, sh_maps=sh, sh_bounds=bounds, reset_budget=0.10)
    s = j["stats"]
    assert s["status"] == "optimal", s
    assert len(j["sh_delta"]) == 8 and len(j["coil_currents"]) == 6
    assert np.all(np.abs(j["sh_delta"]) <= 5.0 + 1e-6)
    # with more variables the objective's target cannot be worse than currents alone
    assert s["after_target_rmse_hz"] <= a["after_target_rmse_hz"] + 1e-3 or \
        abs(s["after_target_offset_hz"]) <= abs(a["after_target_offset_hz"]) + 1e-3
    # guard: harmonics reset, currents on -> rest of brain within 1.10 x array-off
    assert s["reset_rest_rmse_hz"] <= 1.10 * s["before_rest_rmse_hz"] + 0.5, s
    assert s["reset_target_rmse_hz"] <= 1.10 * s["before_target_rmse_hz"] + 0.5, s
    assert np.allclose(j["reset_residual"], f + np.tensordot(C, j["coil_currents"], axes=([3], [0])))


def test_empty_target_refused():
    f, brain, target, C, aff = _head()
    try:
        solve_array_ofc(f, brain, np.zeros_like(target), C, aff)
    except VendorShimError:
        return
    raise AssertionError("an empty target must be refused")


if __name__ == "__main__":
    for t in (test_offset_falls_rest_within_budget, test_more_offset_weight_more_alignment,
              test_joint_sh_respects_reset_guard, test_empty_target_refused):
        t()
    print("all passed")
