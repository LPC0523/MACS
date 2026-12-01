"""Background worker for system-shim optimisation, with or without a coil."""
import numpy as np
from PySide6.QtCore import QThread, Signal

from core.hybrid_shim import joint_optimize


class SystemShimWorker(QThread):
    """Joint spherical-harmonic + local-coil solve, off the UI thread."""

    progress = Signal(str)
    finished = Signal(dict)
    error = Signal(str)

    def __init__(self, b0, basis, brain_mask, affine, shape,
                 coil_maps, coil_names, pfc_imax, lam_sh, lam_pfc, parent=None,
                 sh_terms=None, sh_bounds=None,
                 scanner_baseline=None, scanner_limits=None,
                 roi_mask=None, lambda_rest=1.0,
                 objective="rmse", rest_budget=0.03,
                 subject_dir=None, magnitude_path=None,
                 dicom_dir=None, phase_path=None, vendor_epi_kind="BOLD",
                 vendor_epi_dz=0.0, vendor_fm_orders=2,
                 w_off=0.03, slice_mm=2.0, inplane_mm=2.0, reset_budget=0.10,
                 pfc_itot=None):
        super().__init__(parent)
        # "rmse": region-weighted least squares (joint_optimize).
        # "sh_ls": scanner harmonics only, centred least squares.
        # "vendor_ofc": mode A -- the scanner's volume shim is reproduced from its own field map (PALB0Map, taken
        # with the array off) and only the array currents are designed, for the OFC. See core/vendor_shim.py.
        self.objective = objective
        self.rest_budget = float(rest_budget)
        self.subject_dir = subject_dir
        self.magnitude_path = magnitude_path
        self.dicom_dir = dicom_dir
        self.phase_path = phase_path
        self.vendor_epi_kind = vendor_epi_kind
        self.vendor_epi_dz = float(vendor_epi_dz)       # EPI box centre relative to the field-map box, mm
        self.vendor_fm_orders = int(vendor_fm_orders)   # 2: field map taken with the volume shim; 0: default (no shim)
        # "vendor_ofc": mode A with a compact target (OFC): offset weight and the EPI voxel for the gradient terms
        self.w_off = float(w_off)
        self.slice_mm = float(slice_mm)
        self.inplane_mm = float(inplane_mm)
        # "vendor_ofc_sh": the same with the console harmonics as variables; guard if the scanner resets them
        self.reset_budget = float(reset_budget)
        self.b0 = b0
        self.basis = basis
        self.brain_mask = brain_mask
        self.affine = affine
        self.shape = shape
        # Already on this subject's grid, straight from the one-click run.
        self.coil_maps = coil_maps
        self.coil_names = list(coil_names or [])
        self.pfc_imax = pfc_imax
        # sum |I| over the array, A (the amplifier supply); None = no array-wide cap
        self.pfc_itot = float(pfc_itot) if pfc_itot else None
        self.lam_sh = lam_sh
        self.lam_pfc = lam_pfc
        # Which system harmonics may be retuned, and by how much. None keeps
        # the original 2nd-order-only behaviour.
        self.sh_terms = sh_terms
        self.sh_bounds = sh_bounds
        self.scanner_baseline = scanner_baseline
        self.scanner_limits = scanner_limits
        # Target region for the objective's weighting. None = whole brain, one
        # vote per voxel, which lets a 5.7% region lose its own array.
        self.roi_mask = roi_mask
        self.lambda_rest = lambda_rest

    def run(self):
        try:
            import numpy as _np

            if self.coil_maps is not None and len(self.coil_names):
                pfc_names = list(self.coil_names)
                n_pfc = len(pfc_names)
                pfc_array = _np.asarray(self.coil_maps, dtype=_np.float64)
                self.progress.emit(f"线圈场图：{n_pfc} 通道（复用一键匀场的结果）")
            else:
                # SH-only: an empty coil block rather than a second solver, so
                # the objective and the bounds handling are the same code in
                # both modes.
                pfc_names = []
                n_pfc = 0
                pfc_array = _np.zeros((*self.shape, 0), dtype=_np.float64)
                self.progress.emit("仅系统 SH 模式：不使用局部线圈")

            if self.objective == "sh_ls":
                self.finished.emit(self._run_sh_ls())
                return
            if self.objective == "vendor_ofc":
                self.finished.emit(self._run_vendor_ofc(pfc_names, n_pfc, pfc_array))
                return
            if self.objective == "vendor_ofc_sh":
                self.finished.emit(self._run_vendor_ofc_sh(pfc_names, n_pfc, pfc_array))
                return

            # Whole-brain RMSE, with no region held back. `joint_optimize`
            # subtracts the temporal mask from its target region and penalises
            # degradation there; passing an empty one turns both off, which is
            # what "不保护颞叶" means -- rather than a second code path.
            temporal = _np.zeros_like(self.brain_mask)

            (delta_sh, i_pfc, residual, stats, res,
             scanner_delta, local_sh_equiv) = joint_optimize(
                self.b0, self.basis, self.brain_mask, temporal,
                pfc_array, n_pfc, self.pfc_imax,
                0.0, self.lam_sh, self.lam_pfc,
                log_cb=self.progress.emit,
                sh_terms=self.sh_terms, sh_bounds=self.sh_bounds,
                scanner_baseline=self.scanner_baseline,
                scanner_limits=self.scanner_limits,
                roi_mask=self.roi_mask, lambda_rest=self.lambda_rest,
                pfc_itot=self.pfc_itot)

            for k in sorted(stats):
                if not k.startswith("_"):
                    self.progress.emit(f"  {k}: {stats[k]:.1f}")

            self.finished.emit({
                "sh_terms": list(self.sh_terms) if self.sh_terms else None,
                "delta_sh": delta_sh,
                # What the scanner is told, after removing the component the
                # coils already produce -- see hybrid_shim.local_sh_equivalent.
                "scanner_delta": scanner_delta,
                "local_sh_equiv": local_sh_equiv,
                "i_pfc": i_pfc,
                "residual": residual,
                "stats": stats,
                "pfc_names": pfc_names,
                "pfc_imax": self.pfc_imax,
                "success": bool(res.success),
                "nit": int(res.nit),
            })
        except Exception as e:
            self.error.emit(f"{type(e).__name__}: {e}")

    def _vendor_epi_field(self, n_pfc):
        """The field the EPI will see with the array off: the scanner's volume shim reproduced from PALB0Map."""
        import numpy as _np

        from core import vendor_shim as vs

        if self.roi_mask is None:
            raise RuntimeError("厂商匀场模式需要目标 ROI：请在「一键匀场」页选择「眶额」或「前额叶」后重新计算。")
        if not n_pfc:
            raise RuntimeError("厂商匀场模式只优化线圈电流，请勾选「联合线圈优化」。")
        if not self.dicom_dir or not self.phase_path:
            raise RuntimeError("找不到原始 DICOM 目录：请在「一键匀场」页重新拖入 DICOM 文件夹并计算。")
        sh8 = ["A10", "A11", "B11", "A20", "A21", "B21", "A22", "B22"]
        brain = _np.asarray(self.brain_mask, dtype=bool)

        self.progress.emit("[厂商匀场] 读取场图序列的匀场框与采集时间 …")
        box_fm, t_fm = vs.fieldmap_context(self.dicom_dir, self.phase_path)
        maps = vs.find_vendor_maps(self.dicom_dir)
        if not maps:
            raise RuntimeError("DICOM 文件夹中没有 PALB0Map（厂商低分辨率场图），无法复现厂商匀场。")
        vm = vs.latest_vendor_map_before(maps, t_fm)
        self.progress.emit(f"  厂商场图：序列 {vm.series_number}（{vm.acquisition_time}），场图序列框 "
                           f"{_np.round(box_fm.size_mm).astype(int).tolist()} mm，中心 z = {box_fm.center_ras[2]:.1f} mm")
        if len(maps) > 1 and maps[-1] is not vm:
            self.progress.emit("  ⚠ 场图之后还有新的 PALB0Map：如果它是线圈打开后采的，EPI 将按它匀场，本结果不适用。")
        # Which shim state the field map is in can be read from the data: after a volume shim the order <= 2 part
        # carries a few percent of the brain's field variance (3-9% on 13 sessions), without one most of it (77-86%).
        frac = vs.low_order_fraction(self.b0, brain, self.affine)
        looks = "volume" if frac < 0.3 else "default"
        chosen = "volume" if self.vendor_fm_orders >= 2 else "default"
        self.progress.emit(f"  场图 0–2 阶占全脑方差 {100 * frac:.0f}%：看起来是 {looks}（界面选择：{chosen}）")
        if looks != chosen:
            self.progress.emit(f"  ⚠ 场图匀场模式可能选错了：数据看起来是「{looks}」，请核对场图序列的匀场设置后再计算。")
        if self.vendor_fm_orders >= 2:
            fit_fm = vs.vendor_fit(vm, box_fm, sh8)
        else:
            # default = no shim: the field map is in the same state as the PALB0Map, nothing to undo
            fit_fm = vs.VendorFit(list(sh8), 0.0, _np.zeros(len(sh8)), 0)
            self.progress.emit("  场图为 default（未匀场）：场图与 PALB0Map 处于同一状态")
        box_epi = vs.ShimBox.preset(self.vendor_epi_kind, box_fm.center_ras[2] + self.vendor_epi_dz)
        fit_epi = vs.vendor_fit(vm, box_epi, sh8)
        self.progress.emit(f"  EPI 框（{self.vendor_epi_kind}）：{_np.round(box_epi.size_mm).astype(int).tolist()} mm，"
                           f"中心 z = {box_epi.center_ras[2]:.1f} mm，拟合体素 {fit_epi.n_voxels}")
        f_epi = vs.transfer_field(self.b0, self.affine, fit_fm, fit_epi, mask=brain)
        return f_epi, fit_epi, vm, box_epi, sh8

    def _vendor_result(self, out, objective, fit_epi, vm, box_epi, sh8, pfc_names, reference=None):
        """Log the predicted scanner change for read-back and pack the result (no SH to enter)."""
        import numpy as _np

        stats = out["stats"]
        d = fit_epi.predicted_console_delta
        self.progress.emit("[厂商匀场] 预测扫描仪将对 EPI 做的改变（仅供 EPI 后读回核对，不要在控制台输入）：")
        self.progress.emit("  " + "，".join(f"{t} {v:+.1f}" for t, v in zip(sh8, d)) +
                           f"；f0 {fit_epi.predicted_f0_shift_hz:+.1f} Hz（相对 PALB0Map 采集时的状态）")
        stats["_objective"] = objective
        stats["_vendor_predicted_delta"] = {t: float(v) for t, v in zip(sh8, d)}
        stats["_vendor_predicted_f0_hz"] = float(fit_epi.predicted_f0_shift_hz)
        stats["_vendor_map_series"] = int(vm.series_number)
        stats["_vendor_epi_box"] = {"kind": self.vendor_epi_kind, "center_ras": box_epi.center_ras.tolist(),
                                    "size_mm": box_epi.size_mm.tolist()}
        terms = list(self.sh_terms) if self.sh_terms else sh8
        zeros = _np.zeros(len(terms))
        return {"sh_terms": terms, "delta_sh": zeros, "scanner_delta": zeros,
                "local_sh_equiv": zeros, "i_pfc": out["coil_currents"], "residual": out["residual"],
                "stats": stats, "pfc_names": pfc_names, "pfc_imax": self.pfc_imax,
                "success": stats["status"] == "optimal", "nit": 0, "reference": reference}

    def _run_vendor_ofc_sh(self, pfc_names, n_pfc, pfc_array):
        """OFC objective with the console harmonics as variables, entered in the EPI prescan after the first EPI.

        The baseline ('当前值') must be what the prescan shows after that first EPI, i.e. the scanner's own volume
        shim; with the field map and the EPI sharing the shim box that is also the field map's state.
        """
        import numpy as _np

        from core import vendor_shim as vs
        from core.adaptive_joint import verify_scanner_bounds
        from core.hybrid_shim import SH2

        f_epi, fit_epi, vm, box_epi, sh8 = self._vendor_epi_field(n_pfc)
        brain = _np.asarray(self.brain_mask, dtype=bool)
        terms = list(self.sh_terms) if self.sh_terms else list(SH2)
        self.progress.emit(f"[眶额 · SH + 线圈] 频偏权重 {self.w_off:g}，其余脑区预算 {100 * self.rest_budget:g}%，"
                           f"SH 重置保护 {100 * self.reset_budget:g}%，SH 变量 {len(terms)} 项")
        out = vs.solve_array_ofc(f_epi, brain, self.roi_mask, pfc_array, self.affine, imax=self.pfc_imax, itot=self.pfc_itot,
                                 w_off=self.w_off, rest_budget=self.rest_budget, slice_mm=self.slice_mm,
                                 inplane_mm=self.inplane_mm, log_cb=self.progress.emit,
                                 sh_maps=[self.basis[t] for t in terms], sh_bounds=list(self.sh_bounds),
                                 reset_budget=self.reset_budget)
        delta = _np.asarray(out["sh_delta"], float)
        stats = out["stats"]
        if self.scanner_baseline is not None and self.scanner_limits is not None:
            stats["_scanner_violations"] = verify_scanner_bounds(
                delta, self.scanner_baseline, self.scanner_limits, names=terms)
        stats["_objective"] = "vendor_ofc_sh"
        self.progress.emit("[眶额 · SH + 线圈] 在第一个 EPI 之后的 prescan 中输入「最终值」一栏的 SH；"
                           "之后不要改匀场框、不要采新的 PALB0Map，否则 SH 会被重置")
        return {"sh_terms": terms, "delta_sh": delta, "scanner_delta": delta,
                "local_sh_equiv": _np.zeros(len(terms)), "i_pfc": out["coil_currents"],
                "residual": out["residual"], "stats": stats, "pfc_names": pfc_names,
                "pfc_imax": self.pfc_imax, "success": stats["status"] == "optimal", "nit": 0,
                "reference": f_epi, "reset_residual": out.get("reset_residual")}

    def _run_vendor_ofc(self, pfc_names, n_pfc, pfc_array):
        """Mode A with a compact target: OFC offset (small weight) + intravoxel gradients in all three directions."""
        import numpy as _np

        from core import vendor_shim as vs

        f_epi, fit_epi, vm, box_epi, sh8 = self._vendor_epi_field(n_pfc)
        brain = _np.asarray(self.brain_mask, dtype=bool)
        self.progress.emit(f"[眶额目标] 频偏权重 {self.w_off:g}，其余脑区预算 {100 * self.rest_budget:g}%，"
                           f"EPI 体素 {self.inplane_mm:g}×{self.inplane_mm:g}×{self.slice_mm:g} mm")
        out = vs.solve_array_ofc(f_epi, brain, self.roi_mask, pfc_array, self.affine, imax=self.pfc_imax, itot=self.pfc_itot,
                                 w_off=self.w_off, rest_budget=self.rest_budget, slice_mm=self.slice_mm,
                                 inplane_mm=self.inplane_mm, log_cb=self.progress.emit)
        return self._vendor_result(out, "vendor_ofc", fit_epi, vm, box_epi, sh8, pfc_names, reference=f_epi)

    def _run_sh_ls(self):
        """Scanner harmonics only, centred least squares. Same result schema."""
        import numpy as _np

        from core.adaptive_joint import verify_scanner_bounds
        from core.geometry_shim import solve_sh_centred
        from core.hybrid_shim import SH2

        terms = list(self.sh_terms) if self.sh_terms else list(SH2)
        self.progress.emit("[目标] 仅 SH：全脑最小二乘，统一频偏交给扫描仪频率校准（不使用线圈）")
        out = solve_sh_centred(self.b0, self.brain_mask, [self.basis[n] for n in terms],
                               self.sh_bounds, roi_mask=self.roi_mask,
                               log_cb=self.progress.emit)
        delta, stats = out["scanner_sh_delta"], out["stats"]
        if self.scanner_baseline is not None and self.scanner_limits is not None:
            stats["_scanner_violations"] = verify_scanner_bounds(
                delta, self.scanner_baseline, self.scanner_limits, names=terms)
        stats["_objective"] = "sh_ls"
        return {"sh_terms": terms, "delta_sh": delta, "scanner_delta": delta,
                "local_sh_equiv": _np.zeros(len(terms)), "i_pfc": _np.zeros(0),
                "residual": out["residual"], "stats": stats, "pfc_names": [],
                "pfc_imax": self.pfc_imax, "success": stats["status"] == "optimal", "nit": 0}
