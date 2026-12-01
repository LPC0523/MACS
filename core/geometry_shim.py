"""EPI-geometry objective: align regional frequencies, keep the rest of the brain.

The other objectives on the system-shim page minimise a spread -- RMSE or std
inside a region. A spread is blind to the one property that moves an EPI image:
the *mean* frequency of a region relative to the rest of the head. In EPI that
offset is a displacement along the phase-encoding axis,

    d [voxels] = kappa * (f - f_brain) / BW_PE,

and a region that is uniformly 40 Hz off is shifted as a block no matter how
small its std is. On the retrospective 5 T cohort (26 participants, predicted
fields) raising global spherical-harmonic order from 4 to 6 cut PFC std by
19 Hz and left the PFC offset near 40 Hz and the fraction of displaced voxels
unchanged; aligning the regional frequencies instead reduced displacement at
every order.

What this module solves
-----------------------
    minimise   mean_PFC (f - f_brain)^2 + mean_TEMP (f - f_brain)^2
               + w * dy^2 * mean_{PFC u TEMP core} (df/dy)^2
    subject to rest RMS <= (1 + rest_budget) * rest RMS of the SH-only solve
               scanner delta inside the deployment window, |i| <= imax

* `f_brain` is the brain mean, so both regional terms are offsets *and*
  spreads about the frequency the scanner will be on.
* The gradient term is along the phase-encoding axis (A-P), on the field
  smoothed by `smooth_vox` voxels; `J - 1 = kappa * dy / BW_PE * df/dy`, so
  without it the solution trades regional alignment for local compression.
  `w = 256` at `dy = 2 mm` is the weight the cohort analysis settled on: the
  smallest that kept the PFC Jacobian anomaly at the SH-only level while
  keeping the displacement gain.
* `rest` is `brain & ~pfc` (temporal lobes included), held against the
  whole-brain SH-only solution, i.e. what the scanner alone would deliver.

The variables are the scanner delta itself and the coil currents. The box is
therefore on exactly what the console receives -- there is no `theta - K i`
step between the solve and the console here, and so no way for a solution that
passes the solver's box to arrive outside the console's window.

The uniform offset is not penalised: it shifts the whole image, which does not
distort it. It is reported as `centre_frequency_hz` and the page offers it as
an f0 correction, as for the other objectives.

Nothing is clipped after the solve. A returned vector outside its constraints
raises.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi

from core.controllability_audit import _factor, _rms, _solve_ls

__all__ = ["solve_geometry_shim", "pe_axis_of", "DEFAULT_EPI", "GeometryShimError"]

#: Readouts the result is reported for: (label, BW_PE Hz/pixel, PE voxel mm,
#: effective readout factor). kappa is the measured ratio of real to nominal
#: distortion -- about 0.7-1.0 for the 5 T BOLD protocol and 0.4-0.55 for the
#: two-shot DTI, each estimated from paired data. Reporting only.
DEFAULT_EPI = (("BOLD", 32.26, 2.2, 0.8), ("DTI", 17.21, 1.5, 0.5))

#: Slack above the rest cap tolerated as solver round-off, Hz.
TOL_HZ = 1e-3


class GeometryShimError(RuntimeError):
    """The request cannot be met, or a returned vector violates it."""


def pe_axis_of(affine) -> int:
    """Array axis that runs anterior-posterior, i.e. the EPI phase-encode axis.

    Axial EPI at this site encodes A-P. Taking it from the affine rather than
    assuming axis 1 keeps the gradient on the right axis when a field map
    arrives in another storage order.
    """
    import nibabel as nib

    codes = nib.aff2axcodes(np.asarray(affine))
    for i, c in enumerate(codes):
        if c in ("A", "P"):
            return i
    raise GeometryShimError(f"no anterior-posterior axis in orientation {codes}")


def _smoothed_pe_gradient(vol, brain, norm, sigma, axis, step_mm):
    """d/dy of the field smoothed inside the brain only, in Hz/mm.

    Normalised convolution: smoothing across the brain edge would mix in the
    zeros outside and invent a gradient at every boundary voxel.
    """
    sm = ndi.gaussian_filter(np.where(brain, vol, 0.0), sigma) / norm
    return np.gradient(sm, axis=axis) / step_mm


def solve_geometry_shim(b0, brain_mask, pfc_mask, temporal_mask, sh_maps,
                        coil_maps, affine, scanner_bounds, imax: float = 3.0,
                        rest_budget: float = 0.03, w_grad: float = 256.0,
                        dy_mm: float = 2.0, smooth_vox: float = 1.5,
                        epi=DEFAULT_EPI, w_pfc: float = 1.0, log_cb=None,
                        itot: float = None) -> dict:
    """Solve the geometry objective. See the module docstring.

    `sh_maps`: list of 3-D maps, Hz per unit of console setting, in the order
    of `scanner_bounds`. `coil_maps`: (X, Y, Z, n) in Hz/A, or None for
    scanner harmonics only. `scanner_bounds`: per-term (lo, hi) on the delta,
    from `SystemShimState.delta_bounds`.

    Returns a dict with `scanner_sh_delta`, `coil_currents`, `residual` (the
    field after the shim, uniform offset included), `stats` and the SH-only
    reference it was held against.
    """
    log = log_cb or (lambda *_: None)
    b0 = np.asarray(b0, dtype=np.float64)
    brain = np.asarray(brain_mask, dtype=bool)
    pfc = np.asarray(pfc_mask, dtype=bool) & brain
    tem = np.asarray(temporal_mask, dtype=bool) & brain & ~pfc
    rest = brain & ~pfc
    for name, m in (("PFC", pfc), ("temporal", tem), ("rest", rest)):
        if not m.any():
            raise GeometryShimError(f"{name} region is empty inside the brain mask")

    S = [np.asarray(m, dtype=np.float64) for m in sh_maps]
    n_sh = len(S)
    n_ch = 0 if coil_maps is None else int(coil_maps.shape[-1])
    C = [] if not n_ch else [np.asarray(coil_maps[..., k], dtype=np.float64)
                             for k in range(n_ch)]
    cols = S + C
    sb = np.asarray(scanner_bounds, dtype=float).reshape(n_sh, 2)
    lo = np.r_[sb[:, 0], np.full(n_ch, -abs(imax))]
    hi = np.r_[sb[:, 1], np.full(n_ch, abs(imax))]
    if np.any(lo > hi):
        raise GeometryShimError("scanner window has lo > hi")

    # ---- brain-centred regional designs
    mb_b = float(b0[brain].mean())
    mb_c = np.array([float(c[brain].mean()) for c in cols])

    def factor(m):
        A = np.stack([c[m] for c in cols], axis=-1) - mb_c
        return _factor(A, b0[m] - mb_b)

    f_pfc, f_tem, f_rest, f_brain = factor(pfc), factor(tem), factor(rest), factor(brain)

    # ---- phase-encode gradient design on the eroded PFC + temporal core
    ax = pe_axis_of(affine)
    step = float(np.linalg.norm(np.asarray(affine)[:3, ax]))
    core = (pfc | tem) & ndi.binary_erosion(brain, iterations=2)
    if not core.any():
        raise GeometryShimError("PFC and temporal regions vanish after erosion")
    norm = np.maximum(ndi.gaussian_filter(brain.astype(float), smooth_vox), 1e-3)
    grad_b = _smoothed_pe_gradient(b0, brain, norm, smooth_vox, ax, step)
    grad_c = [_smoothed_pe_gradient(c, brain, norm, smooth_vox, ax, step) for c in cols]
    f_grad = _factor(np.stack([g[core] for g in grad_c], axis=-1), grad_b[core])
    log(f"  几何目标：PFC {int(pfc.sum()):,} / 颞叶 {int(tem.sum()):,} 体素，"
        f"梯度轴 {'xyz'[ax]}（{step:.2f} mm），w={w_grad:g}，dy={dy_mm:g} mm")

    # ---- SH-only reference: what the scanner alone delivers for the brain
    lo_sh, hi_sh = lo.copy(), hi.copy()
    lo_sh[n_sh:] = 0.0; hi_sh[n_sh:] = 0.0
    x_ref, _ = _solve_ls(f_brain[0], f_brain[1], lo_sh, hi_sh, name="sh_only_reference")
    rest_ref = _rms(*f_rest, x_ref)
    cap = rest_ref * (1.0 + float(rest_budget))
    x_floor, _ = _solve_ls(f_rest[0], f_rest[1], lo, hi, name="rest_floor")
    if cap < _rms(*f_rest, x_floor) - TOL_HZ:
        raise GeometryShimError(
            f"rest cap {cap:.2f} Hz is below the lowest reachable rest RMS")

    # ---- the objective, as one sum of squares
    sw = np.sqrt(float(w_grad)) * float(dy_mm)
    sp = np.sqrt(float(w_pfc))        # PFC term weight relative to temporal
    R = np.vstack([sp * f_pfc[0], f_tem[0], sw * f_grad[0]])
    u = np.r_[sp * f_pfc[1], f_tem[1], sw * f_grad[1]]
    l1 = [(np.arange(n_sh, n_sh + n_ch), float(itot))] if (itot and n_ch) else None
    x, info = _solve_ls(R, u, lo, hi, soc=[(*f_rest, cap)], name="geometry", l1=l1)

    rest_hz = _rms(*f_rest, x)
    over_box = max(float(np.max(lo - x, initial=0.0)), float(np.max(x - hi, initial=0.0)))
    if rest_hz - cap > TOL_HZ or over_box > 1e-6:
        raise GeometryShimError(
            f"solution violates its constraints: rest {rest_hz:.3f} / cap {cap:.3f} Hz, "
            f"box by {over_box:.2e}")

    def apply(xv):
        out = b0.copy()
        for k, c in enumerate(cols):
            out += xv[k] * c
        return out

    residual, ref_field = apply(x), apply(x_ref)
    stats = _report(b0, ref_field, residual, brain, pfc, tem, x, x_ref, cols,
                    grad_b, grad_c, ax, epi, n_sh)
    stats.update({
        "rest_reference_hz": float(rest_ref), "rest_cap_hz": float(cap),
        "rest_budget": float(rest_budget), "w_grad": float(w_grad), "dy_mm": float(dy_mm),
        "solver": info["solver"], "status": info["status"],
        "violation": float(max(rest_hz - cap, over_box, 0.0)),
        "coil_at_limit": int(np.sum(np.abs(np.abs(x[n_sh:]) - abs(imax)) < 1e-3)) if n_ch else 0,
    })
    log(f"  PFC 频偏 {stats['pfc_offset_pre']:+.1f} → {stats['pfc_offset_post']:+.1f} Hz，"
        f"颞叶 {stats['temporal_offset_pre']:+.1f} → {stats['temporal_offset_post']:+.1f} Hz；"
        f"其余脑区 RMS {rest_hz:.1f} / 上限 {cap:.1f} Hz")
    for lab, *_ in epi:
        log(f"  预测 {lab} PFC 位移 RMS：仅 SH {stats[f'{lab}_pfc_disp_mm_ref']:.2f} mm → "
            f"本方案 {stats[f'{lab}_pfc_disp_mm_post']:.2f} mm；"
            f"颞叶 {stats[f'{lab}_temporal_disp_mm_ref']:.2f} → {stats[f'{lab}_temporal_disp_mm_post']:.2f} mm")
    return {"scanner_sh_delta": x[:n_sh].copy(), "coil_currents": x[n_sh:].copy(),
            "residual": residual, "reference_residual": ref_field,
            "reference_sh_delta": x_ref[:n_sh].copy(), "stats": stats}


def solve_sh_centred(b0, brain_mask, sh_maps, scanner_bounds, roi_mask=None,
                     log_cb=None) -> dict:
    """Scanner harmonics only: whole-brain least squares with the uniform
    offset free, inside the console window.

    This is the SH-only reference the geometry objective is held against, as a
    condition of its own. The offset is left to the scanner's frequency
    adjustment, which EPI protocols run before every series; spending the
    harmonics on it (the RMSE path's `centre=False`) costs spatial uniformity --
    on the cohort, whole-brain std 53.1 -> 48.1 Hz median when it is freed.
    No regularisation.
    """
    log = log_cb or (lambda *_: None)
    b0 = np.asarray(b0, dtype=np.float64)
    brain = np.asarray(brain_mask, dtype=bool)
    S = [np.asarray(m, dtype=np.float64) for m in sh_maps]
    sb = np.asarray(scanner_bounds, dtype=float).reshape(len(S), 2)
    mb_c = np.array([float(c[brain].mean()) for c in S])
    A = np.stack([c[brain] for c in S], axis=-1) - mb_c
    R, u = _factor(A, b0[brain] - float(b0[brain].mean()))[:2]
    x, info = _solve_ls(R, u, sb[:, 0], sb[:, 1], name="sh_centred")
    residual = b0 + sum(xk * c for xk, c in zip(x, S))

    def rmse(v, m):
        return float(np.sqrt(np.mean(v[m] ** 2)))

    st = {"centre_frequency_hz": float(np.mean(residual[brain])),
          "solver": info["solver"], "status": info["status"]}
    regions = [("brain", brain)]
    if roi_mask is not None and np.any(np.asarray(roi_mask, bool) & brain):
        roi = np.asarray(roi_mask, bool) & brain
        regions.append(("roi", roi)); st["_roi_voxels"] = int(roi.sum())
    for rn, rm in regions:
        st[f"{rn}_rmse_pre"], st[f"{rn}_rmse_post"] = rmse(b0, rm), rmse(residual, rm)
        st[f"{rn}_std_pre"], st[f"{rn}_std_post"] = float(np.std(b0[rm])), float(np.std(residual[rm]))
    log(f"  仅 SH（中心化最小二乘）：全脑 std {st['brain_std_pre']:.1f} → {st['brain_std_post']:.1f} Hz，"
        f"统一频偏 {st['centre_frequency_hz']:+.1f} Hz 留给扫描仪频率校准")
    return {"scanner_sh_delta": x.copy(), "residual": residual, "stats": st}


def _report(b0, ref_field, residual, brain, pfc, tem, x, x_ref, cols, grad_b, grad_c,
            ax, epi, n_sh):
    """The page's usual keys, plus offsets and predicted displacement."""
    def rmse(v, m):
        return float(np.sqrt(np.mean(v[m] ** 2)))

    st = {}
    for rn, rm in (("brain", brain), ("roi", pfc), ("temporal", tem)):
        st[f"{rn}_rmse_pre"], st[f"{rn}_rmse_post"] = rmse(b0, rm), rmse(residual, rm)
        st[f"{rn}_std_pre"], st[f"{rn}_std_post"] = float(np.std(b0[rm])), float(np.std(residual[rm]))
    st["_roi_voxels"] = int(pfc.sum())
    st["centre_frequency_hz"] = float(np.mean(residual[brain]))
    fields = {"pre": (b0, grad_b), "ref": (ref_field, grad_b + sum(c * g for c, g in zip(x_ref, grad_c))),
              "post": (residual, grad_b + sum(c * g for c, g in zip(x, grad_c)))}
    core = ndi.binary_erosion(brain, iterations=2)
    for tag, (f, g) in fields.items():
        fb = float(np.mean(f[brain]))
        st[f"pfc_offset_{tag}"] = float(np.mean(f[pfc]) - fb)
        st[f"temporal_offset_{tag}"] = float(np.mean(f[tem]) - fb)
        for lab, bw, dy, kappa in epi:
            for rn, rm in (("pfc", pfc), ("temporal", tem)):
                d = kappa * (f[rm] - fb) / bw
                st[f"{lab}_{rn}_disp_mm_{tag}"] = float(np.sqrt(np.mean(d ** 2)) * dy)
                st[f"{lab}_{rn}_gt1vox_{tag}"] = 100.0 * float(np.mean(np.abs(d) > 1))
                j = kappa * dy / bw * g[rm & core]
                st[f"{lab}_{rn}_jacobian_anomaly_{tag}"] = 100.0 * float(np.mean(np.abs(j) > 0.15))
    return st
