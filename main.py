"""MACS — Multi-channel Active Coil Shimming. Qt application entry point."""
import sys
import os

# Ensure core module is importable
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def _force_utf8_console() -> None:
    """Stop console writes from killing the pipeline on non-ASCII log text.

    The packaged build runs with console=True, and a Chinese Windows console
    is GBK. Printing a check mark then raises UnicodeEncodeError inside the
    worker thread, which aborted the whole B0 run with
    "'gbk' codec can't encode character '\\u2713'". Reconfiguring to UTF-8
    with errors='replace' fixes every such message at once, rather than
    hunting down individual glyphs.
    """
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError, OSError):
            pass  # detached or already wrapped; nothing to do


_force_utf8_console()

from PySide6.QtWidgets import QApplication
from PySide6.QtGui import QIcon
from core.version import banner, version_string
from main_window import MainWindow


def selftest() -> int:
    """`MACS.exe --selftest` — verify a build has everything it needs.

    Checks atlas resolution and the optional ANTsPy backend without opening a
    window, so a packaged build can be validated from the command line.
    """
    from core.paths import app_base, find_atlases

    print(banner())
    print(f"frozen   : {getattr(sys, 'frozen', False)}")
    print(f"app_base : {app_base()}")

    failures = []

    mni, pfc = find_atlases()
    for label, p in (("MNI atlas", mni), ("PFC mask", pfc)):
        if p and os.path.exists(p):
            print(f"[OK]   {label}: {p}")
        else:
            print(f"[FAIL] {label}: not found")
            failures.append(label)

    try:
        import ants
        print(f"[OK]   ANTsPy {ants.__version__}")
    except Exception as e:
        print(f"[FAIL] ANTsPy unavailable: {type(e).__name__}: {e}")
        failures.append("ANTsPy")

    for mod in ("numpy", "scipy", "nibabel", "serial", "matplotlib"):
        try:
            __import__(mod)
            print(f"[OK]   {mod}")
        except Exception as e:
            print(f"[FAIL] {mod}: {e}")
            failures.append(mod)

    # C++ brain extraction: the accurate BET backend. Without it the pipeline
    # falls back to HD-BET CLI, or refuses to run entirely.
    try:
        from core.cpp_bet_bridge import diagnose, why_unavailable
        err = why_unavailable()
        if err:
            print(f"[FAIL] cpp_bet: {err}")
            failures.append("cpp_bet")
        else:
            print("[OK]   cpp_bet (C++ U-Net brain extraction)")
        for line in diagnose().splitlines():
            print(f"       {line}")
    except Exception as e:
        print(f"[FAIL] cpp_bet bridge: {type(e).__name__}: {e}")
        failures.append("cpp_bet")

    # Linear encoding: the page is in the navigation, so its solver has to be
    # in the build. Importing cvxpy is the weaker claim -- the solvers are
    # compiled extensions reached through plugin modules, and a bundle can
    # carry the front end with no back end. So this solves a real cone
    # program: three perfectly linear channels whose +-3 A box gives exactly
    # 1200 Hz/m. No coil map, no serial port, no network.
    try:
        import cvxpy
        solvers = cvxpy.installed_solvers()
        usable = [s for s in ("CLARABEL", "SCS") if s in solvers]
        if usable:
            print(f"[OK]   cvxpy {cvxpy.__version__}, solvers: {', '.join(usable)}")
        else:
            print(f"[FAIL] no CLARABEL or SCS; have {solvers}")
            failures.append("SOCP solver")
    except Exception as e:
        print(f"[FAIL] cvxpy unavailable: {type(e).__name__}: {e}")
        failures.append("cvxpy")
        usable = []

    # EPI-geometry objective on the system-shim page: a real cone program on a
    # small synthetic head, against the modules the package actually carries.
    try:
        import numpy as _np
        from core.geometry_shim import solve_geometry_shim
        _n = (16, 18, 14); _a = _np.diag([-3.0, 3.0, 3.0, 1.0]); _a[:3, 3] = [24.0, -27.0, -21.0]
        _ii = _np.stack(_np.meshgrid(*[_np.arange(k) for k in _n], indexing="ij"), -1).astype(float)
        _xyz = _ii @ _a[:3, :3].T + _a[:3, 3]; _x, _y, _z = _xyz[..., 0], _xyz[..., 1], _xyz[..., 2]
        _br = (_x / 20) ** 2 + (_y / 23) ** 2 + (_z / 17) ** 2 < 1
        _pf = _br & (_y > 10); _tm = _br & (_np.abs(_x) > 10) & (_y < 6)
        _b0 = 80 * _np.exp(-((_y - 20) ** 2 + (_z + 6) ** 2) / 60) + 0.3 * _y
        _sh = [_x, _y, _z, _x * _y / 20, _y * _z / 20, _x * _z / 20, (_x ** 2 - _y ** 2) / 20, (2 * _z ** 2 - _x ** 2 - _y ** 2) / 20]
        _cm = _np.stack([200.0 / (1 + ((_x - cx) ** 2 + (_y - 28) ** 2 + _z ** 2) / 80) for cx in (-10, 0, 10)], -1)
        _r = solve_geometry_shim(_b0, _br, _pf, _tm, _sh, _cm, _a, [(-1e4, 1e4)] * 8, w_pfc=2.0)
        if _r["stats"]["status"] == "optimal":
            print("[OK]   EPI-geometry shim SOCP solves")
        else:
            print(f"[FAIL] EPI-geometry shim status {_r['stats']['status']}")
            failures.append("geometry shim")
    except Exception as e:
        print(f"[FAIL] EPI-geometry shim: {type(e).__name__}: {e}")
        failures.append("geometry shim")


    print("SELFTEST FAILED: " + ", ".join(failures) if failures else "SELFTEST PASSED")
    return 1 if failures else 0


def _hide_own_console() -> None:
    """Hide the console window, but only when it belongs to us.

    The build stays console=True on purpose: `MACS.exe --selftest` has to be
    able to print, and `scripts/check_package.py` reads that output over a
    pipe. A windowed build would give the GUI a clean launch and leave both
    with nowhere to write.

    So the console is created and then hidden. The ownership test is what makes
    that safe. Launched from Explorer or a shortcut, Windows creates a console
    for this process and hiding it removes the black window nobody asked for.
    Launched from an existing cmd or PowerShell, the process *inherits* that
    console -- hiding it would hide the user's own terminal mid-session, so the
    window's owning process ID is compared against ours first and left alone
    when it differs.

    Not called for --selftest: that is a command-line entry point and its whole
    purpose is the text it prints.
    """
    if sys.platform != "win32":
        return
    try:
        import ctypes
        from ctypes import wintypes

        k32 = ctypes.windll.kernel32
        u32 = ctypes.windll.user32
        hwnd = k32.GetConsoleWindow()
        if not hwnd:
            return                      # no console attached at all
        owner = wintypes.DWORD()
        u32.GetWindowThreadProcessId(wintypes.HWND(hwnd), ctypes.byref(owner))
        if owner.value != k32.GetCurrentProcessId():
            return                      # somebody else's terminal
        u32.ShowWindow(wintypes.HWND(hwnd), 0)      # SW_HIDE
    except Exception:
        # A missing console API is not a reason to refuse to start.
        pass


def main():
    _hide_own_console()
    print(banner())

    app = QApplication(sys.argv)
    app.setApplicationName("MACS")
    app.setApplicationVersion(version_string(short=True).lstrip("v"))
    app.setOrganizationName("MRI System Lab")

    # Load icon if available
    icon_path = os.path.join(os.path.dirname(__file__), "resources", "shimlab_icon.png")
    if os.path.exists(icon_path):
        app.setWindowIcon(QIcon(icon_path))

    window = MainWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        sys.exit(selftest())
    main()
