"""The scanner's own volume shim, reproduced offline, and the array designed on top of it.

What the UIH 5 T scanner does (phantom experiment and DICOM headers, 2026-11):

  * Every EPI series runs a *volume* shim before it acquires: the receive frequency and the eight first- and
    second-order harmonics are fitted by least squares to the scanner's low-resolution field map over all
    voxels with signal inside the series' shim box. Whatever was typed at the console is overwritten.
  * That field map is the series pair PALB0Map_P (field in Hz, 5 mm, dTE 1.38 ms, background -367) and
    PALB0Map_M (magnitude). It is acquired only by series whose protocol ticks "B0map online"; our EPI
    protocols do not, so every EPI series reuses the most recent PALB0Map.
  * The shim box is stored per series in the private tag (0065,1039) as
    [x offset, x size, y offset, y size, z offset, z size] in mm. The z offset is the slab centre with the
    sign reversed (box 19 <-> slab centre z = -19.4 mm); x and y offsets have always been 0.

Mode A, the working protocol this module serves: acquire the PALB0Map with the array OFF, then switch it on.
The scanner never sees the array, so the harmonics it will apply to a series are fixed by that map and that
series' box, and can be computed here. The array is then designed on the field the EPI will actually see:

    f_series = f_PAL - c0_series - S . c_series                        (scanner shim of one series)
    f_EPI    = f_FM + (c0_FM - c0_EPI) + S . (c_FM - c_EPI)            (field map moved to the EPI shim state)
    r(i)     = f_EPI + C i                                             (array on; scanner unaware of it)

Assumptions still to be confirmed on the scanner are marked ASSUMPTION; `vendor_fit` reports the predicted
console change so that each one can be checked against the values read back after a series.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

PAL_PHASE = "PALB0Map_P"
PAL_MAG = "PALB0Map_M"
#: Background value of PALB0Map_P outside the object.
PAL_BACKGROUND_HZ = -366.0
BOX_TAG = (0x0065, 0x1039)
#: Protocol defaults seen in the headers, for planning before the EPI exists.
BOX_PRESETS = {"BOLD": (250.0, 250.0, 175.0), "DTI": (190.0, 190.0, 140.0), "B0MAP": (190.0, 190.0, 140.0)}


class VendorShimError(RuntimeError):
    pass


@dataclass
class ShimBox:
    """Axis-aligned box in RAS world coordinates (mm)."""
    center_ras: np.ndarray
    size_mm: np.ndarray
    source: str = ""

    @classmethod
    def from_tag(cls, values, source: str = "") -> "ShimBox":
        v = [float(x) for x in values]
        if len(v) != 6:
            raise VendorShimError(f"shim box tag has {len(v)} values, expected 6")
        xo, xs, yo, ys, zo, zs = v
        # ASSUMPTION: offsets are scanner coordinates with the head-foot axis reversed relative to DICOM z;
        # only z has been observed non-zero (z offset 19 <-> slab centre at z = -19.4 mm).
        return cls(np.array([xo, yo, -zo]), np.array([xs, ys, zs]), source)

    @classmethod
    def preset(cls, kind: str, slab_center_z_ras: float) -> "ShimBox":
        return cls(np.array([0.0, 0.0, float(slab_center_z_ras)]), np.array(BOX_PRESETS[kind.upper()]), f"preset {kind}")

    def mask(self, affine, shape) -> np.ndarray:
        """Voxels of a grid whose centres lie inside the box."""
        ijk = np.stack(np.meshgrid(*[np.arange(n) for n in shape[:3]], indexing="ij"), -1).reshape(-1, 3)
        xyz = (np.c_[ijk, np.ones(len(ijk))] @ np.asarray(affine, float).T)[:, :3]
        inside = np.all(np.abs(xyz - self.center_ras) <= self.size_mm / 2 + 1e-6, axis=1)
        return inside.reshape(shape[:3])


@dataclass
class VendorMap:
    field_hz: np.ndarray
    magnitude: np.ndarray
    affine: np.ndarray
    series_number: int
    acquisition_time: str
    path: str = ""

    @property
    def time_s(self) -> float:
        return _time_seconds(self.acquisition_time)


@dataclass
class VendorFit:
    """Least-squares fit of [1, harmonics] to a vendor map inside a box, in the shim page's units."""
    terms: list
    c0_hz: float
    coef: np.ndarray                  # per term, in console units (the basis is calibrated Hz per unit)
    n_voxels: int
    mask: np.ndarray = field(repr=False, default=None)

    @property
    def predicted_console_delta(self) -> np.ndarray:
        """What the scanner will add to its current setting: it cancels the fitted field."""
        return -self.coef

    @property
    def predicted_f0_shift_hz(self) -> float:
        return self.c0_hz

    def field_on(self, affine, shape) -> np.ndarray:
        """The field this fit removes, evaluated on another grid."""
        from core.hybrid_shim import build_sh_basis
        basis = build_sh_basis(affine, shape)
        out = np.full(tuple(shape[:3]), self.c0_hz, dtype=float)
        for t, c in zip(self.terms, self.coef):
            out = out + c * basis[t]
        return out


# ----------------------------------------------------------------------------- DICOM

def _time_seconds(t: str) -> float:
    """'hhmmss.ff', 'hh:mm:ss' or 'YYYYMMDD hhmmss.ff' -> seconds (date included when given, so that
    sessions spread over two days -- re-tests copied into one folder -- still sort correctly)."""
    t = str(t or "").strip()
    if not t:
        return float("nan")
    if " " in t:
        import datetime as _dt
        d, t = t.split(" ", 1)
        try:
            day = _dt.date(int(d[:4]), int(d[4:6]), int(d[6:8])).toordinal() * 86400.0
        except ValueError:
            day = 0.0
        return day + _time_seconds(t)
    if ":" in t:
        hh, mm, ss = (t.split(":") + ["0", "0"])[:3]
        return int(hh) * 3600 + int(mm) * 60 + float(ss)
    return int(t[:2]) * 3600 + int(t[2:4]) * 60 + float(t[4:] or 0)


def _series_dirs(root):
    for dp, _, fn in os.walk(root):
        files = [f for f in fn if not f.startswith(".")]
        if files:
            yield Path(dp), files


def acquisition_stamp(h) -> str:
    """'YYYYMMDD hhmmss.ff' from a header (series date/time as fallback)."""
    d = str(getattr(h, "AcquisitionDate", "") or getattr(h, "SeriesDate", "") or getattr(h, "StudyDate", "") or "")
    t = str(getattr(h, "AcquisitionTime", "") or getattr(h, "SeriesTime", "") or "")
    return f"{d} {t}".strip() if d else t


def _read_header(path):
    import pydicom
    return pydicom.dcmread(str(path), stop_before_pixels=True, force=True)


def _load_stack(series_dir: Path, files):
    import pydicom
    from core.dicom_to_nifti import _build_affine, _pixel_data, _slice_position
    ds = [pydicom.dcmread(str(series_dir / f), force=True) for f in files]
    ds = [d for d in ds if hasattr(d, "PixelData")]
    ds.sort(key=_slice_position)
    vol = np.stack([_pixel_data(d).T for d in ds], axis=-1)       # [row, column, slice] as in dicom_to_nifti
    vol = np.transpose(vol, (1, 0, 2))
    return vol.astype(np.float64), _build_affine(ds), ds[0]


def find_vendor_maps(dicom_root) -> list[VendorMap]:
    """Every PALB0Map_P series under a folder, paired with the magnitude series closest in time."""
    phases, mags = [], []
    for d, files in _series_dirs(dicom_root):
        try:
            h = _read_header(d / files[0])
        except Exception:
            continue
        desc = str(getattr(h, "SeriesDescription", ""))
        if desc.startswith(PAL_PHASE):
            phases.append((d, files, h))
        elif desc.startswith(PAL_MAG):
            mags.append((d, files, h))
    out = []
    for d, files, h in phases:
        t = _time_seconds(acquisition_stamp(h))
        if not mags:
            raise VendorShimError(f"{d.name}: no {PAL_MAG} series to go with it")
        md, mf, mh = min(mags, key=lambda m: abs(_time_seconds(acquisition_stamp(m[2])) - t))
        f_vol, aff, _ = _load_stack(d, files)
        m_vol, _, _ = _load_stack(md, mf)
        out.append(VendorMap(f_vol, m_vol, aff, int(getattr(h, "SeriesNumber", 0) or 0),
                             acquisition_stamp(h), str(d)))
    out.sort(key=lambda v: v.time_s)
    return out


def latest_vendor_map_before(maps: list[VendorMap], acquisition_time: str) -> VendorMap:
    t = _time_seconds(acquisition_time)
    before = [m for m in maps if m.time_s <= t]
    if not before:
        raise VendorShimError("no PALB0Map was acquired before this series")
    return before[-1]


def series_shim_box(dicom_root, description_contains: str) -> tuple[ShimBox, str]:
    """Shim box and acquisition time of the latest series whose description contains the given text."""
    hits = []
    for d, files in _series_dirs(dicom_root):
        try:
            h = _read_header(d / files[0])
        except Exception:
            continue
        if description_contains.lower() in str(getattr(h, "SeriesDescription", "")).lower():
            tag = h.get(BOX_TAG)
            if tag is not None:
                st = acquisition_stamp(h)
                hits.append((_time_seconds(st), tag.value, d.name, st))
    if not hits:
        raise VendorShimError(f"no series matching '{description_contains}' carries a shim box")
    t, val, name, at = max(hits, key=lambda x: x[0])
    return ShimBox.from_tag(val, source=name), at


# ----------------------------------------------------------------------------- the scanner's fit

def vendor_fit(vmap: VendorMap, box: ShimBox, sh_terms, signal_fraction: float = 0.15) -> VendorFit:
    """Repeat the scanner's volume shim: LS of [1, harmonics] over the signal voxels inside the box.

    ASSUMPTION: 'signal' is magnitude above `signal_fraction` of its 99th percentile and not background;
    the scanner's own threshold and any weighting are not known.
    """
    from core.hybrid_shim import build_sh_basis
    f, m = vmap.field_hz, vmap.magnitude
    sig = (f > PAL_BACKGROUND_HZ) & (m > signal_fraction * np.percentile(m[m > 0], 99))
    V = sig & box.mask(vmap.affine, f.shape)
    if V.sum() < 50:
        raise VendorShimError(f"only {int(V.sum())} vendor-map voxels inside the shim box")
    basis = build_sh_basis(vmap.affine, f.shape)
    A = np.c_[np.ones(V.sum()), np.stack([basis[t][V] for t in sh_terms], 1)]
    c = np.linalg.lstsq(A, f[V], rcond=None)[0]
    return VendorFit(list(sh_terms), float(c[0]), c[1:].copy(), int(V.sum()), V)


def transfer_field(b_fm, fm_affine, fit_fm: VendorFit, fit_epi: VendorFit, mask=None) -> np.ndarray:
    """Move a field map from the shim state of its own series to the shim state of the EPI series.

    A field map taken with the 'default' setting is not shimmed at all: pass a zero fit for it.
    """
    shape = np.shape(b_fm)
    out = np.asarray(b_fm, float) + fit_fm.field_on(fm_affine, shape) - fit_epi.field_on(fm_affine, shape)
    if mask is not None:
        out = np.where(mask, out, 0.0)
    return out


def series_header_by_uid(dicom_root, series_uid: str):
    """Header of the first file of the series with this SeriesInstanceUID, or None."""
    for d, files in _series_dirs(dicom_root):
        try:
            h = _read_header(d / files[0])
        except Exception:
            continue
        if str(getattr(h, "SeriesInstanceUID", "")) == str(series_uid):
            return h
    return None


def fieldmap_context(dicom_root, phase_nifti_path) -> tuple[ShimBox, str]:
    """Shim box and acquisition time of the field-map series MACS actually used (found by its UID)."""
    import json
    side = str(phase_nifti_path)
    for suf in (".nii.gz", ".nii"):
        if side.endswith(suf):
            side = side[: -len(suf)]
    meta = json.load(open(side + ".json", encoding="utf-8"))
    h = series_header_by_uid(dicom_root, meta.get("SeriesInstanceUID", ""))
    if h is None:
        raise VendorShimError("the field-map series was not found in the DICOM folder")
    tag = h.get(BOX_TAG)
    if tag is None:
        raise VendorShimError("the field-map series has no shim box (0065,1039)")
    return ShimBox.from_tag(tag.value, source=str(getattr(h, "SeriesDescription", ""))), acquisition_stamp(h)


def solve_array_on_vendor_shim(f_epi, brain, pfc, temporal, coil_maps, affine, imax: float = 3.0,
                               w_pfc: float = 2.0, log_cb=None, **kw) -> dict:
    """Geometry objective over the array currents alone; the scanner's harmonics are fixed and known."""
    from core.geometry_shim import solve_geometry_shim
    zero = [np.zeros(np.shape(f_epi))]
    out = solve_geometry_shim(f_epi, brain, pfc, temporal, zero, coil_maps, affine, [(0.0, 0.0)],
                              imax=imax, w_pfc=w_pfc, log_cb=log_cb, **kw)
    out["scanner_sh_delta"] = np.zeros(0)
    return out


def _smooth_grad(v, brain, axis, step_mm, sigma_vox=0.5):
    """d v / d axis (Hz/mm) of v smoothed within the brain, so the derivative does not see the brain edge."""
    from scipy import ndimage as ndi
    norm = np.maximum(ndi.gaussian_filter(brain.astype(float), sigma_vox), 1e-3)
    return np.gradient(ndi.gaussian_filter(np.where(brain, v, 0.0), sigma_vox) / norm, axis=axis) / step_mm


def solve_array_ofc(f_epi, brain, target, coil_maps, affine, imax: float = 3.0, w_off: float = 0.03,
                    rest_budget: float = 0.03, slice_mm: float = 2.0, inplane_mm: float = 2.0,
                    te_s: float = 0.025, log_cb=None, sh_maps=None, sh_bounds=None,
                    reset_budget: float = 0.10, itot: float = None) -> dict:
    """Array currents (and optionally console harmonics) for a compact target (the orbitofrontal cortex).

    minimise   w_off * mean_T (f - mean_brain f)^2  +  sum_a d_a^2 * mean_core (df/da)^2
    subject to |i_c| <= imax,  RMS_rest(f - mean_brain f) <= (1 + rest_budget) * the same with the array off

    f = f_epi + C i (+ S s); T = target; core = T in the brain eroded by one voxel; rest = brain outside T; d_a =
    the EPI voxel extent along a (in-plane, in-plane, slice). The first term moves the target's mean frequency to
    the brain's (EPI geometry), the second limits intravoxel dephasing (signal loss), which the gradients set.
    w_off = 0.03 was chosen on 14 sessions: the offset roughly halves and the predicted loss does not grow.

    With `sh_maps` (Hz per console unit) and `sh_bounds` [(lo, hi)] the console harmonics are variables too:
    the values are entered in the EPI prescan after the first EPI, where the scanner keeps them. The array could
    then make a large low-order field and let the harmonics cancel it; if a later adjustment resets the harmonics
    that field would stay. The guard holds the rest of the brain and the target, each with the currents alone
    (harmonics reset), to (1 + reset_budget) x their array-off RMS. 0.10 on 14 sessions: OFC std equivalent order 4.4 (5.0 unguarded,
    whose reset field was far worse than no array), and a reset costs at most ~10% in the rest of the brain.
    """
    from scipy import ndimage as ndi
    import nibabel as nib
    from core.controllability_audit import _factor, _rms, _solve_ls
    from core.geometry_shim import pe_axis_of

    log = log_cb or (lambda *_: None)
    brain = np.asarray(brain, bool); target = np.asarray(target, bool) & brain
    if target.sum() < 50:
        raise VendorShimError(f"目标区只有 {int(target.sum())} 个脑内体素，无法优化")
    C = np.asarray(coil_maps, float); n_coil = C.shape[-1]
    sh_maps = [np.asarray(m, float) for m in (sh_maps or [])]; n_sh = len(sh_maps)
    if n_sh and (sh_bounds is None or len(sh_bounds) != n_sh):
        raise VendorShimError("SH 变量需要与之一一对应的上下限")
    cols = sh_maps + [C[..., c] for c in range(n_coil)]; n = len(cols)
    codes = nib.aff2axcodes(affine)
    si = codes.index("S") if "S" in codes else codes.index("I")
    ax = pe_axis_of(affine); ro = [a for a in range(3) if a not in (ax, si)][0]
    W = {ro: inplane_mm, ax: inplane_mm, si: slice_mm}
    step = {a: float(np.linalg.norm(np.asarray(affine)[:3, a])) for a in range(3)}
    core = target & ndi.binary_erosion(brain, iterations=1)
    rest = brain & ~target
    mb = float(f_epi[brain].mean()); mc = np.array([c[brain].mean() for c in cols])

    Gb = {a: _smooth_grad(f_epi, brain, a, step[a]) for a in range(3)}
    Gc = [{a: _smooth_grad(c, brain, a, step[a]) for a in range(3)} for c in cols]
    k = np.sqrt(target.sum() / max(core.sum(), 1))      # both terms as means over their own voxels
    A = [np.sqrt(w_off) * (np.stack([c[target] for c in cols], -1) - mc)]
    b = [np.sqrt(w_off) * (f_epi[target] - mb)]
    for a, w in W.items():
        A.append(k * w * np.stack([Gc[c][a][core] for c in range(n)], -1)); b.append(k * w * Gb[a][core])
    R, u, _ = _factor(np.vstack(A), np.concatenate(b))
    fr = _factor(np.stack([c[rest] for c in cols], -1) - mc, f_epi[rest] - mb)
    cap = (1.0 + rest_budget) * _rms(*fr, np.zeros(n))
    soc = [(*fr, cap)]
    lo = np.r_[[b[0] for b in (sh_bounds or [])], -imax * np.ones(n_coil)]
    hi = np.r_[[b[1] for b in (sh_bounds or [])], imax * np.ones(n_coil)]
    if n_sh:
        # guard: the same rest-of-brain check with the harmonics back at the scanner's values
        Mr = np.stack([c[rest] for c in cols], -1) - mc
        Mr[:, :n_sh] = 0.0
        frr = _factor(Mr, f_epi[rest] - mb)
        soc.append((*frr, (1.0 + reset_budget) * _rms(*frr, np.zeros(n))))
        # and the target itself: after a reset the OFC must not end up much worse than with the array off
        Mt = np.stack([c[target] for c in cols], -1) - mc
        Mt[:, :n_sh] = 0.0
        frt = _factor(Mt, f_epi[target] - mb)
        soc.append((*frt, (1.0 + reset_budget) * _rms(*frt, np.zeros(n))))
    # Array-wide supply limit: sum |I| over the coil channels (the harmonics are not on that supply).
    l1 = [(np.arange(n_sh, n), float(itot))] if itot else None
    x, info = _solve_ls(R, u, lo, hi, soc=soc, name="ofc", l1=l1)
    x = np.asarray(x, float)
    if info["violation"] > 0.5:
        raise VendorShimError(f"眶额目标求解违反约束 {info['violation']:.2f} Hz（{info['status']}）")

    resid = f_epi + sum(xi * c for xi, c in zip(x, cols))
    resid_reset = f_epi + sum(xi * c for xi, c in zip(x[n_sh:], cols[n_sh:]))

    def summary(f, i):
        g = {a: Gb[a] + sum(i[c] * Gc[c][a] for c in range(n)) for a in range(3)}
        S = np.abs(np.prod([np.sinc(W[a] * g[a][core] * te_s) for a in range(3)], 0))
        fb = f[brain].mean()
        return {"target_offset_hz": float(f[target].mean() - fb),
                "target_rmse_hz": float(np.sqrt(np.mean((f[target] - fb) ** 2))),
                "target_loss_pct": 100.0 * float(np.mean(S < 0.3)),
                "rest_rmse_hz": float(np.sqrt(np.mean((f[rest] - fb) ** 2)))}
    before, after = summary(f_epi, np.zeros(n)), summary(resid, x)
    log(f"[眶额目标] 频偏 {before['target_offset_hz']:+.1f} → {after['target_offset_hz']:+.1f} Hz，"
        f"RMSE {before['target_rmse_hz']:.1f} → {after['target_rmse_hz']:.1f} Hz，"
        f"预测信号丢失 {before['target_loss_pct']:.1f} → {after['target_loss_pct']:.1f}%，"
        f"其余脑区 RMSE {before['rest_rmse_hz']:.1f} → {after['rest_rmse_hz']:.1f} Hz（上限 ×{1 + rest_budget:.2f}）")
    stats = {"status": "optimal" if str(info["status"]).startswith("optimal") else str(info["status"]),
             "solver": info["solver"],
             **{f"before_{kk}": v for kk, v in before.items()}, **{f"after_{kk}": v for kk, v in after.items()},
             "w_off": float(w_off), "n_target": int(target.sum())}
    out = {"coil_currents": x[n_sh:], "sh_delta": x[:n_sh], "residual": resid, "stats": stats}
    if n_sh:
        reset = summary(resid_reset, np.r_[np.zeros(n_sh), x[n_sh:]])
        stats.update({f"reset_{kk}": v for kk, v in reset.items()}, reset_budget=float(reset_budget))
        log(f"[眶额目标] 若 SH 被扫描仪重置（电流仍开）：频偏 {reset['target_offset_hz']:+.1f} Hz，"
            f"RMSE {reset['target_rmse_hz']:.1f} Hz，其余脑区 RMSE {reset['rest_rmse_hz']:.1f} Hz"
            f"（上限 ×{1 + reset_budget:.2f}）")
        out["reset_residual"] = resid_reset
    return out


def low_order_fraction(b0, brain, affine) -> float:
    """Fraction of the brain's field variance explained by a least-squares fit of orders 0-2.

    Tells the field map's shim state apart: after the scanner's volume shim it is a few percent (3-9% on 13
    sessions at 5 T), on a map taken without shimming most of the variance (77-86%).
    """
    from core.hybrid_shim import build_sh_basis
    brain = np.asarray(brain, bool)
    y = np.asarray(b0, float)[brain]
    if y.size < 100 or np.var(y) == 0:
        return float("nan")
    B = build_sh_basis(affine, np.shape(b0))
    A = np.c_[np.ones(y.size), np.stack([B[t][brain] for t in ("A10", "A11", "B11", "A20", "A21", "B21", "A22", "B22")], 1)]
    r = y - A @ np.linalg.lstsq(A, y, rcond=None)[0]
    return float(1.0 - np.var(r) / np.var(y))
