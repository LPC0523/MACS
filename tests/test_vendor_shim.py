"""The offline copy of the scanner's volume shim does what it claims, on a synthetic head.

    D:\\python.exe tests\\test_vendor_shim.py

  1  the shim box selects exactly the voxels whose centres are inside it
  2  the box tag is parsed with the observed sign convention
  3  the vendor fit recovers a field that is pure [1, SH8] exactly, inside the box only
  4  transfer_field moves a map between two shim states exactly as the scanner model defines them
  5  the array solve on a fixed vendor shim respects |i| <= imax and returns the field it produced
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
warnings.filterwarnings("ignore")
import numpy as np

from core.hybrid_shim import build_sh_basis
from core.vendor_shim import (PAL_BACKGROUND_HZ, ShimBox, VendorMap, solve_array_on_vendor_shim, transfer_field,
                              vendor_fit)
from test_geometry_shim import make_case

SH8 = ["A10", "A11", "B11", "A20", "A21", "B21", "A22", "B22"]
FAIL = []


def check(name, ok, detail=""):
    print(f"  [{'OK' if ok else 'FAIL'}] {name}" + (f"  {detail}" if detail else ""))
    if not ok:
        FAIL.append(name)


def main():
    b0, brain, pfc, tem, _, coils, aff = make_case()
    shape = b0.shape
    basis = build_sh_basis(aff, shape)

    # 1 box mask
    box = ShimBox(np.array([0.0, 0.0, -4.0]), np.array([40.0, 60.0, 30.0]))
    m = box.mask(aff, shape)
    ijk = np.argwhere(np.ones(shape, bool)); xyz = (np.c_[ijk, np.ones(len(ijk))] @ aff.T)[:, :3]
    ref = (np.abs(xyz[:, 0]) <= 20) & (np.abs(xyz[:, 1]) <= 30) & (np.abs(xyz[:, 2] + 4) <= 15)
    check("box mask", np.array_equal(m.ravel(), ref), f"{int(m.sum())} voxels")

    # 2 tag parsing
    b = ShimBox.from_tag(["0.0", "190", "0.0", "190", "19.0", "140"])
    check("box tag", np.allclose(b.center_ras, [0, 0, -19]) and np.allclose(b.size_mm, [190, 190, 140]))

    # 3 exact recovery of a pure low-order field, background outside the head
    rng = np.random.default_rng(1)
    true_c = rng.normal(0, 30, 8); c0 = 12.0
    low = c0 + sum(c * basis[t] for c, t in zip(true_c, SH8))
    head = brain                                            # signal only inside the synthetic head
    vm = VendorMap(np.where(head, low, PAL_BACKGROUND_HZ - 1), np.where(head, 100.0, 0.0), aff, 1, "120000")
    big = ShimBox(np.zeros(3), np.array([500.0, 500.0, 500.0]))
    fit = vendor_fit(vm, big, SH8)
    check("vendor fit recovers [1, SH8]", np.allclose(fit.coef, true_c, atol=1e-6) and abs(fit.c0_hz - c0) < 1e-6,
          f"max err {np.abs(fit.coef - true_c).max():.2e}")
    check("predicted console change cancels the fit", np.allclose(fit.predicted_console_delta, -true_c))

    # 4 transfer between two shim states of the same vendor map
    f_pal = b0 + low
    vm2 = VendorMap(np.where(head, f_pal, PAL_BACKGROUND_HZ - 1), np.where(head, 100.0, 0.0), aff, 1, "120000")
    box_fm = ShimBox(np.array([0.0, 0.0, 0.0]), np.array([80.0, 80.0, 40.0]))
    box_epi = ShimBox(np.array([0.0, 0.0, -6.0]), np.array([80.0, 80.0, 60.0]))
    ffm, fep = vendor_fit(vm2, box_fm, SH8), vendor_fit(vm2, box_epi, SH8)
    shim = lambda ft: f_pal - ft.c0_hz - sum(c * basis[t] for c, t in zip(ft.coef, SH8))
    moved = transfer_field(shim(ffm), aff, ffm, fep)
    check("transfer field", np.allclose(moved, shim(fep), atol=1e-8), f"max err {np.abs(moved - shim(fep)).max():.2e}")
    check("the two boxes give different shims", np.abs(ffm.coef - fep.coef).max() > 1e-3)

    # 5 array on top of a fixed vendor shim
    f_epi = np.where(brain, shim(fep), 0.0)
    out = solve_array_on_vendor_shim(f_epi, brain, pfc, tem, coils, aff, imax=3.0)
    i = np.asarray(out["coil_currents"])
    check("|i| <= imax", np.all(np.abs(i) <= 3.0 + 1e-6), f"max {np.abs(i).max():.2f} A")
    produced = f_epi + coils @ i
    check("residual is the field produced", np.allclose(out["residual"][brain], produced[brain], atol=1e-6))
    print("all passed" if not FAIL else f"FAILED: {FAIL}")
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
