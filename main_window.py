"""Main window: a top bar, a workflow strip and one wide workbench.

The scan runs in a fixed order -- load the field map and shim once, optionally
hand the console shim to the joint optimiser, send the currents, check the
result -- so the window shows that order as a strip of steps instead of a menu.
The two utilities that sit outside the sequence (B0 map processing, self-check)
are buttons in the top bar.

Stack indices are unchanged (0 one-click, 1 system shim, 2 Teensy, 3 results,
4 B0 map, 5 self-check): pages ask for a page by index through `request_page`,
and the smoke test walks the stack by index.
"""
import os
from PySide6.QtWidgets import (
    QMainWindow, QWidget, QHBoxLayout, QVBoxLayout, QStackedWidget, QLabel,
    QPushButton, QScrollArea, QFrame, QButtonGroup, QSizePolicy,
)
from PySide6.QtCore import Qt, QThread, QTimer, Signal, Slot
from PySide6.QtGui import QPixmap, QImage

from widgets.b0_widget import B0Widget
from widgets.shim_widget import ShimWidget
from widgets.system_shim_widget import SystemShimWidget
from widgets.results_widget import ResultsWidget
from widgets.teensy_widget import TeensyWidget
from widgets.selfcheck_widget import SelfCheckWidget
from core.theme import stylesheet, palette
from core.version import version_string


#: Workflow steps: (stack index, zh, en, zh hint, en hint).
_STEPS = [
    (0, "一键匀场", "One-click shim", "导入场图 · 求解电流", "load map · solve"),
    (1, "系统匀场", "System shim", "二阶匀场联合 · 可选", "joint with console SH · optional"),
    (2, "电流下发", "Send currents", "写入驱动器", "write to the driver"),
    (3, "结果复核", "Review", "匀场前后对比", "before / after"),
]
#: Utilities outside the sequence: (stack index, zh, en).
_TOOLS = [(4, "B0 图处理", "B0 map"), (5, "系统自检", "Self-check")]

#: How long to give a worker thread to finish after being asked to stop, in ms.
#: Long enough for a solver iteration or a serial read to return, short enough
#: that closing the window still feels immediate.
_THREAD_STOP_MS = 3000

#: Threads that would not stop in time, kept alive and unparented so neither
#: Qt nor Python destroys one while it is still running.
_ORPHANED_THREADS = []


class _StepButton(QPushButton):
    """One step of the workflow strip: a numbered disc, a name and a hint.

    Its look is driven by the dynamic property `state` ("done", "todo") plus
    Qt's checked state for the current step, so the stylesheet owns all colour.
    """

    def __init__(self, number: int, parent=None):
        super().__init__(parent)
        self.setObjectName("stepBtn")
        self.setCheckable(True)
        self.setCursor(Qt.PointingHandCursor)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.setMinimumHeight(54)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(14, 6, 14, 6)
        lay.setSpacing(10)
        self.disc = QLabel(str(number))
        self.disc.setObjectName("stepDisc")
        self.disc.setAlignment(Qt.AlignCenter)
        self.disc.setFixedSize(28, 28)
        self.disc.setAttribute(Qt.WA_TransparentForMouseEvents)
        text = QVBoxLayout()
        text.setSpacing(0)
        self.name = QLabel()
        self.name.setObjectName("stepName")
        self.hint = QLabel()
        self.hint.setObjectName("stepHint")
        for w in (self.name, self.hint):
            w.setAttribute(Qt.WA_TransparentForMouseEvents)
            text.addWidget(w)
        lay.addWidget(self.disc)
        lay.addLayout(text, 1)
        self._number = number
        self.set_state("todo")

    def set_texts(self, name: str, hint: str):
        self.name.setText(name)
        self.hint.setText(hint)

    def set_state(self, state: str):
        """'done' shows a tick in the disc; anything else shows the number."""
        if self.property("state") == state:
            return
        self.setProperty("state", state)
        self.disc.setProperty("state", state)
        self.disc.setText(str(self._number))
        for w in (self, self.disc):
            w.style().unpolish(w)
            w.style().polish(w)


class MainWindow(QMainWindow):
    # Signal emitted when theme or language changes -- pages can connect to refresh
    theme_changed = Signal(bool)   # True = dark
    lang_changed = Signal(str)     # "zh" or "en"

    def __init__(self):
        super().__init__()
        self.setWindowTitle(f"MACS {version_string(short=True)} — 多通道主动匀场平台")
        self.setMinimumSize(1200, 760)
        self.resize(1480, 920)

        self.dark_mode = False
        self.lang = "zh"

        # Shared application state
        self.app_state = {
            "b0_data": None,
            "b0_vol3d": None,
            "b0_affine": None,
            "b0_label": "",
            "optimal_currents": None,
            "ch_names_active": [],
            "teensy_connected": False,
        }

        # Change this one path when replacing the static application logo.
        self._logo_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                       "resources", "logo.jpg")
        self._visited = {0}

        self._build_ui()
        self._apply_theme()

    # ══════════════════════════════════════════════════════════════════
    #  UI
    # ══════════════════════════════════════════════════════════════════
    def _build_ui(self):
        central = QWidget()
        central.setObjectName("shell")
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        root.addWidget(self._build_top_bar())
        root.addWidget(self._build_step_strip())

        # ── Workbench: the page stack, each page in a scroll area ──
        self.stack = QStackedWidget()
        self.stack.setObjectName("pageStack")
        self.page_shim = ShimWidget(self.app_state)
        self.page_teensy = TeensyWidget(self.app_state)
        self.page_system = SystemShimWidget(self.app_state)
        self.page_b0 = B0Widget(self.app_state)
        self.page_results = ResultsWidget(self.app_state)
        self.page_selfcheck = SelfCheckWidget(self.app_state)

        # Pages ask to navigate rather than reaching into the stack, so a page
        # never needs a reference to the window that contains it.
        for page in (self.page_shim, self.page_system):
            if hasattr(page, "request_page"):
                page.request_page.connect(self.goto_page)

        # Index = position here; see the module docstring.
        pages = [self.page_shim, self.page_system, self.page_teensy,
                 self.page_results, self.page_b0, self.page_selfcheck]
        for p in pages:
            # The step strip / tool buttons already name the page; the old
            # in-page headings only repeated it.
            for lab in p.findChildren(QLabel, "pageTitle"):
                lab.hide()
            scroll = QScrollArea()
            scroll.setWidgetResizable(True)
            scroll.setWidget(p)
            scroll.setFrameShape(QScrollArea.NoFrame)
            self.stack.addWidget(scroll)
        bench = QWidget()
        bench.setObjectName("workbench")
        bl = QVBoxLayout(bench)
        bl.setContentsMargins(18, 10, 18, 6)
        bl.addWidget(self.stack)
        root.addWidget(bench, 1)

        root.addWidget(self._build_status_strip())
        self.statusBar().hide()          # the status strip replaces it

        self._retranslate()
        self.goto_page(0)

        # Cheap poll rather than threading a callback through every page: the
        # pages write to a plain dict, and there is no signal to subscribe to.
        self._status_timer = QTimer(self)
        self._status_timer.timeout.connect(self._update_status)
        self._status_timer.start(1000)

    def _build_top_bar(self) -> QWidget:
        bar = QWidget()
        bar.setObjectName("topBar")
        bar.setFixedHeight(58)
        lay = QHBoxLayout(bar)
        lay.setContentsMargins(18, 6, 14, 6)
        lay.setSpacing(12)

        # No institutional logo in the bar for now; the label stays so the logo can come back by
        # adding it to the layout again.
        self.logo_label = QLabel()
        self.logo_label.hide()
        word = QVBoxLayout()
        word.setSpacing(0)
        self.brand = QLabel("MACS")
        self.brand.setObjectName("brand")
        self.brand_sub = QLabel()
        self.brand_sub.setObjectName("brandSub")
        word.addWidget(self.brand)
        word.addWidget(self.brand_sub)
        lay.addLayout(word)
        lay.addStretch(1)

        self.tool_buttons = {}
        self._nav_group = QButtonGroup(self)
        self._nav_group.setExclusive(True)
        for idx, _zh, _en in _TOOLS:
            b = QPushButton()
            b.setObjectName("toolBtn")
            b.setCheckable(True)
            b.setCursor(Qt.PointingHandCursor)
            b.clicked.connect(lambda _=False, i=idx: self.goto_page(i))
            self._nav_group.addButton(b, idx)
            self.tool_buttons[idx] = b
            lay.addWidget(b)
        rule2 = QFrame()
        rule2.setObjectName("vRule")
        rule2.setFixedSize(1, 24)
        lay.addWidget(rule2)
        self.btn_theme = QPushButton()
        self.btn_theme.setObjectName("chipBtn")
        self.btn_theme.clicked.connect(self._toggle_theme)
        self.btn_lang = QPushButton("EN")
        self.btn_lang.setObjectName("chipBtn")
        self.btn_lang.clicked.connect(self._toggle_lang)
        lay.addWidget(self.btn_theme)
        lay.addWidget(self.btn_lang)
        return bar

    def _build_step_strip(self) -> QWidget:
        strip = QWidget()
        strip.setObjectName("stepStrip")
        lay = QHBoxLayout(strip)
        lay.setContentsMargins(18, 10, 18, 10)
        lay.setSpacing(0)
        self.step_buttons = {}
        for k, (idx, *_rest) in enumerate(_STEPS):
            if k:
                link = QFrame()
                link.setObjectName("stepLink")
                link.setFixedSize(28, 2)
                lay.addWidget(link, 0, Qt.AlignVCenter)
            b = _StepButton(k + 1)
            b.clicked.connect(lambda _=False, i=idx: self.goto_page(i))
            self._nav_group.addButton(b, idx)
            self.step_buttons[idx] = b
            lay.addWidget(b, 1)
        return strip

    def _build_status_strip(self) -> QWidget:
        strip = QWidget()
        strip.setObjectName("statusStrip")
        strip.setFixedHeight(30)
        lay = QHBoxLayout(strip)
        lay.setContentsMargins(18, 0, 18, 0)
        lay.setSpacing(18)
        self.status_items = {}
        for key in ("b0", "cur", "amp"):
            w = QLabel()
            w.setObjectName("statusItem")
            self.status_items[key] = w
            lay.addWidget(w)
        lay.addStretch(1)
        self.status_msg = QLabel()
        self.status_msg.setObjectName("statusMsg")
        lay.addWidget(self.status_msg)
        lab = QLabel("MRI System Lab")
        lab.setObjectName("statusMsg")
        lay.addWidget(lab)
        return strip

    # ══════════════════════════════════════════════════════════════════
    #  Navigation
    # ══════════════════════════════════════════════════════════════════
    @Slot(int)
    def goto_page(self, index: int):
        """Show a page and keep the strip / tool buttons in step."""
        if not 0 <= index < self.stack.count():
            return
        self.stack.setCurrentIndex(index)
        self._visited.add(index)
        b = self._nav_group.button(index)
        if b is not None:
            b.setChecked(True)
        self._update_status()

    def current_page(self) -> int:
        return self.stack.currentIndex()

    def _step_states(self) -> dict:
        """Which workflow steps are done, read from the shared state and the pages."""
        s = self.app_state
        have_b0 = s.get("b0_data") is not None or getattr(self.page_shim, "result", None) is not None
        have_cur = s.get("optimal_currents") is not None
        system_done = getattr(self.page_system, "last_result", None) is not None or \
            getattr(self.page_system, "result", None) is not None
        return {0: have_b0 and have_cur, 1: system_done, 2: bool(s.get("teensy_connected")) and have_cur,
                3: have_cur and 3 in self._visited}

    def _update_status(self):
        s = self.app_state
        zh = self.lang == "zh"
        done = self._step_states()
        for idx, b in self.step_buttons.items():
            b.set_state("done" if done.get(idx) else "todo")

        def item(key, ok, on, off):
            w = self.status_items[key]
            w.setText(("● " if ok else "○ ") + (on if ok else off))
            w.setProperty("ok", "true" if ok else "false")
            w.style().unpolish(w)
            w.style().polish(w)

        item("b0", s.get("b0_data") is not None or getattr(self.page_shim, "result", None) is not None,
             "B0 图已加载" if zh else "B0 map loaded", "B0 图未加载" if zh else "no B0 map")
        item("cur", s.get("optimal_currents") is not None,
             "电流已生成" if zh else "currents ready", "电流未生成" if zh else "no currents")
        item("amp", bool(s.get("teensy_connected")),
             "驱动器已连接" if zh else "driver connected", "驱动器未连接" if zh else "driver offline")
        label = s.get("b0_label") or ""
        self.status_msg.setText(label)

    def _retranslate(self):
        zh = self.lang == "zh"
        self.brand_sub.setText(f"多通道主动匀场平台 · {version_string(short=True)}" if zh
                               else f"Multi-array Active Coil Shimming · {version_string(short=True)}")
        for idx, zh_name, en_name, zh_hint, en_hint in _STEPS:
            self.step_buttons[idx].set_texts(zh_name if zh else en_name, zh_hint if zh else en_hint)
        for idx, zh_name, en_name in _TOOLS:
            self.tool_buttons[idx].setText(zh_name if zh else en_name)
        self.btn_lang.setText("EN" if zh else "中文")
        self.btn_theme.setText(("浅色" if self.dark_mode else "深色") if zh else ("Light" if self.dark_mode else "Dark"))
        self._update_status()

    # ══════════════════════════════════════════════════════════════════
    #  Theme / Language toggles
    # ══════════════════════════════════════════════════════════════════
    def _toggle_theme(self):
        self.dark_mode = not self.dark_mode
        self._apply_theme()
        self._refresh_logo()
        self.theme_changed.emit(self.dark_mode)

    def _toggle_lang(self):
        self.lang = "en" if self.lang == "zh" else "zh"
        self._retranslate()
        self.lang_changed.emit(self.lang)

    def _refresh_logo(self):
        if not os.path.exists(self._logo_path):
            return
        img = QImage(self._logo_path)
        self.logo_label.setPixmap(QPixmap.fromImage(img).scaledToHeight(40, Qt.SmoothTransformation))

    # ══════════════════════════════════════════════════════════════════
    #  Theme stylesheet
    # ══════════════════════════════════════════════════════════════════
    def _apply_theme(self):
        """Apply the stylesheet and let every page restyle itself."""
        self.setStyleSheet(stylesheet(self.dark_mode))
        if hasattr(self, "btn_lang"):
            self._retranslate()
        p = palette(self.dark_mode)
        for page in [self.page_shim, self.page_teensy, self.page_system,
                     self.page_b0, self.page_results]:
            fn = getattr(page, "apply_theme", None)
            if fn:
                fn(self.dark_mode, p)

    def closeEvent(self, event):
        """Stop every background thread before Qt starts deleting things.

        Without this the process aborted on exit with 0xC0000409 and Qt printed
        "QThread: Destroyed while thread '' is still running". Qt delivers
        closeEvent only to top-level windows, so `TeensyWidget.closeEvent` --
        which stops the serial reader and the port-refresh timer -- never ran:
        the page is a child of a QStackedWidget, not a window. Every worker
        (self-check, B0 pipeline, shim, system shim, serial reader) was left
        running while its QThread was destroyed underneath it.

        Pages that own something stoppable get asked first, via `shutdown()`.
        The sweep afterwards is the backstop, and catches a worker started from
        a page that has no `shutdown()` of its own -- closing mid-run used to
        crash the same way.
        """
        for page in (self.page_teensy, self.page_selfcheck, self.page_b0,
                     self.page_shim, self.page_system, self.page_results):
            if page is None:
                continue
            stop = getattr(page, "shutdown", None)
            if callable(stop):
                try:
                    stop()
                except Exception:
                    # A page failing to shut down cleanly must not stop the
                    # window from closing, and must not skip the others.
                    pass

        stubborn = []
        for th in self.findChildren(QThread):
            if not th.isRunning():
                continue
            th.requestInterruption()
            th.quit()
            if not th.wait(_THREAD_STOP_MS):
                stubborn.append(th)

        # `terminate()` is deliberately not used. It kills a thread wherever it
        # happens to be, and these threads run Python -- terminating one that
        # holds the GIL hangs the process outright, which is what happened when
        # the window was closed while the startup self-check was still going.
        # Detaching instead lets Qt tear down without deleting a live QThread;
        # the reference keeps Python from collecting it. The process is exiting
        # anyway, so a worker that will not stop simply goes with it.
        for th in stubborn:
            th.setParent(None)
            _ORPHANED_THREADS.append(th)

        super().closeEvent(event)
