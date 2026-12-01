"""Array-wide total-current cap: sum |I| <= cap in every solver that produces coil currents."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from core.current_limits import l1_capped_minimize, total_current  # noqa: E402
from core.shim_optimize import optimize_currents  # noqa: E402
from core.vendor_shim import solve_array_ofc  # noqa: E402
from core.coil_registry import get_coil  # noqa: E402


def _phantom(n=24, n_ch=12, amp=900.0):
    """A field the free solution needs well over 30 A to cancel."""
    ax = np.arange(n) - n / 2
    X, Y, Z = np.meshgrid(ax, ax, ax, indexing="ij")
    brain = X ** 2 + Y ** 2 + (1.2 * Z) ** 2 < (0.45 * n) ** 2
    rng = np.random.default_rng(0)
    cen = rng.uniform(-8, 8, size=(n_ch, 3))
    C = np.stack([40.0 * np.exp(-(((X - a) / 7) ** 2 + ((Y - b) / 7) ** 2 + ((Z - c) / 7) ** 2)) for a, b, c in cen], -1)
    f = -np.tensordot(C, np.full(n_ch, 2.9) * np.sign(rng.standard_normal(n_ch)), axes=([3], [0]))
    f = np.where(brain, f, 0.0)
    return f, brain, C, X, Y, Z


def test_helper_respects_cap_and_box():
    rng = np.random.default_rng(1)
    A = rng.standard_normal((200, 12)); b = A @ np.full(12, 3.0)
    fg = lambda x: (float(np.sum((A @ x - b) ** 2)), 2 * A.T @ (A @ x - b))
    x, _ = l1_capped_minimize(fg, np.zeros(12), [(-3, 3)] * 12, np.arange(12), 30.0)
    assert total_current(x) <= 30.0 + 1e-6 and np.all(np.abs(x) <= 3.0 + 1e-9)
    assert total_current(x) > 29.0            # the cap binds: it uses the budget, not less


def test_one_click_capped_and_unchanged_below_cap():
    f, brain, C, *_ = _phantom()
    free = optimize_currents(f, brain.astype(np.float32), C, current_limit=3.0, outside_mask=brain)
    assert free["total_current"] > 30.0, free["total_current"]      # the phantom really needs more
    cap = optimize_currents(f, brain.astype(np.float32), C, current_limit=3.0, outside_mask=brain, total_limit=30.0)
    assert cap["total_capped"] and cap["total_current"] <= 30.0 + 1e-6
    assert np.all(np.abs(cap["currents"]) <= 3.0 + 1e-9)
    # a cap the free solution never reaches leaves it exactly as it was
    loose = optimize_currents(f, brain.astype(np.float32), C, current_limit=3.0, outside_mask=brain, total_limit=100.0)
    assert not loose["total_capped"] and np.allclose(loose["currents"], free["currents"])


def test_ofc_solver_capped():
    f, brain, C, X, Y, Z = _phantom()
    target = brain & (Y > 2)
    aff = np.diag([2.0, 2.0, 2.0, 1.0])
    out = solve_array_ofc(f, brain, target, C, aff, imax=3.0, rest_budget=10.0, itot=12.0)
    assert total_current(out["coil_currents"]) <= 12.0 + 1e-4, total_current(out["coil_currents"])


def test_pfc_config_carries_cap():
    c = get_coil("pfc_12ch")
    assert c is not None and abs(c.total_current_limit_a - 30.0) < 1e-9


if __name__ == "__main__":
    for t in (test_helper_respects_cap_and_box, test_one_click_capped_and_unchanged_below_cap,
              test_ofc_solver_capped, test_pfc_config_carries_cap):
        t()
    print("all passed")
