"""Design tokens and global stylesheet (warm paper / ink / deep-teal theme).

Single source of truth for colour. Widgets should read tokens from `palette()`
instead of hard-coding hex values, so light/dark stay consistent everywhere
(including matplotlib figures).
"""

# Font stack: real SF Pro when present, otherwise Windows' UI font.
FONT_UI = '"SF Pro Text", "SF Pro Display", "Segoe UI Variable Text", "Segoe UI", "PingFang SC", "Microsoft YaHei UI", sans-serif'
FONT_MONO = '"SF Mono", "JetBrains Mono", "Cascadia Mono", Consolas, monospace'

_LIGHT = {
    # Warm paper ground, ink text, one deep-teal accent; status colours are the only other hues.
    "bg":          "#f2f0eb",
    "surface":     "#fffefb",
    "surface_alt": "#f8f6f1",
    "sidebar":     "#fbfaf7",
    "separator":   "#dcd8cf",
    "border":      "#d2cdc2",
    "border_soft": "#e6e2d9",
    "text":        "#1e2124",
    "text_2":      "#5d6166",
    "text_3":      "#8a8d91",
    "accent":      "#0e6b6b",
    "accent_hi":   "#0b5a5a",
    "accent_soft": "rgba(14, 107, 107, 0.10)",
    "on_accent":   "#ffffff",
    "success":     "#2f7d32",
    "warning":     "#b26a00",
    "danger":      "#c62828",
    "control":     "#fffefb",
    "control_alt": "#ebe8e1",
    "hover":       "#efece5",
    "track":       "#e0dcd2",
    # matplotlib
    "fig_bg":      "#fffefb",
    "axes_bg":     "#fbfaf6",
    "grid":        "#ebe7de",
    "series_pos":  "#0e6b6b",
    "series_neg":  "#d9822b",
    "series_alt":  "#5b5f97",
}

_DARK = {
    "bg":          "#14171a",
    "surface":     "#1c2024",
    "surface_alt": "#181b1f",
    "sidebar":     "#111417",
    "separator":   "#2b3035",
    "border":      "#363c42",
    "border_soft": "#262b30",
    "text":        "#e8e6e1",
    "text_2":      "#a3a7ab",
    "text_3":      "#7c8085",
    "accent":      "#3fb5ad",
    "accent_hi":   "#56c7bf",
    "accent_soft": "rgba(63, 181, 173, 0.16)",
    "on_accent":   "#0f1214",
    "success":     "#5cbf60",
    "warning":     "#e0a030",
    "danger":      "#ef5350",
    "control":     "#22272c",
    "control_alt": "#1c2024",
    "hover":       "#2a3036",
    "track":       "#3a4047",
    # matplotlib
    "fig_bg":      "#1c2024",
    "axes_bg":     "#181b1f",
    "grid":        "#2b3035",
    "series_pos":  "#3fb5ad",
    "series_neg":  "#e8964a",
    "series_alt":  "#9a9ee0",
}


def palette(dark: bool) -> dict:
    """Colour tokens for the active appearance."""
    return dict(_DARK if dark else _LIGHT)


def stylesheet(dark: bool) -> str:
    """Global QSS. Covers every standard control so pages need little of their own."""
    p = palette(dark)
    return f"""
    * {{
        font-family: {FONT_UI};
        font-size: 14px;
    }}

    QMainWindow, QDialog {{ background: {p['bg']}; }}
    QWidget#pageStack, QScrollArea {{ background: {p['bg']}; border: none; }}
    QScrollArea > QWidget > QWidget {{ background: transparent; }}

    QLabel {{ color: {p['text']}; background: transparent; }}
    QLabel#pageTitle {{
        font-size: 22px; font-weight: 600; color: {p['text']};
        letter-spacing: -0.4px; padding: 2px 0 0 0;
    }}
    QLabel#pageSubtitle {{ font-size: 14px; color: {p['text_2']}; padding-bottom: 4px; }}
    QLabel#sectionTitle {{
        font-size: 15px; font-weight: 600; color: {p['text']};
        padding-top: 8px; letter-spacing: -0.2px;
    }}
    QLabel#hint {{ font-size: 12px; color: {p['text_3']}; }}
    QLabel#sectionLabel {{
        font-size: 11px; font-weight: 700; letter-spacing: 1.5px;
        color: {p['text_3']}; padding-top: 4px;
    }}
    QLabel#placeholder {{
        color: {p['text_3']}; font-size: 14px; padding: 40px;
        border: 1px dashed {p['border']}; border-radius: 8px; background: {p['surface_alt']};
    }}
    QLabel#statusOk {{ font-size: 13px; color: {p['success']}; }}
    QLabel#statusWarn {{ font-size: 13px; color: {p['warning']}; }}
    QLabel#statusErr {{ font-size: 13px; color: {p['danger']}; }}

    /* ── Shell: top bar, workflow strip, status strip ───── */
    QWidget#shell, QWidget#workbench {{ background: {p['bg']}; }}
    QWidget#topBar {{ background: {p['surface']}; border-bottom: 1px solid {p['separator']}; }}
    QLabel#brand {{
        font-family: {FONT_MONO}; font-size: 19px; font-weight: 700;
        letter-spacing: 3px; color: {p['text']};
    }}
    QLabel#brandSub {{ font-size: 11px; color: {p['text_2']}; letter-spacing: 0.5px; }}
    QFrame#vRule {{ background: {p['separator']}; border: none; }}
    QPushButton#toolBtn {{
        background: transparent; border: none; border-bottom: 2px solid transparent;
        border-radius: 0; color: {p['text_2']}; padding: 8px 6px; margin: 0 4px;
        font-size: 13px; font-weight: 500;
    }}
    QPushButton#toolBtn:hover {{ color: {p['text']}; }}
    QPushButton#toolBtn:checked {{ color: {p['accent']}; border-bottom: 2px solid {p['accent']}; }}
    QPushButton#chipBtn {{
        background: transparent; border: 1px solid {p['border']}; border-radius: 13px;
        padding: 3px 12px; font-size: 12px; color: {p['text_2']};
    }}
    QPushButton#chipBtn:hover {{ background: {p['hover']}; color: {p['text']}; }}

    QWidget#stepStrip {{ background: {p['bg']}; }}
    QPushButton#stepBtn {{
        background: {p['surface']}; border: 1px solid {p['border_soft']};
        border-radius: 8px; padding: 0; text-align: left;
    }}
    QPushButton#stepBtn:hover {{ border: 1px solid {p['border']}; }}
    QPushButton#stepBtn:checked {{ border: 2px solid {p['accent']}; background: {p['accent_soft']}; }}
    QLabel#stepDisc {{
        background: {p['control_alt']}; color: {p['text_2']};
        border-radius: 14px; font-family: {FONT_MONO}; font-size: 13px; font-weight: 700;
    }}
    QLabel#stepDisc[state="done"] {{ background: {p['accent']}; color: {p['on_accent']}; }}
    QLabel#stepName {{ font-size: 14px; font-weight: 600; color: {p['text']}; }}
    QLabel#stepHint {{ font-size: 11px; color: {p['text_3']}; }}
    QFrame#stepLink {{ background: {p['border']}; border: none; }}

    QWidget#statusStrip {{ background: {p['surface']}; border-top: 1px solid {p['separator']}; }}
    QLabel#statusItem {{ font-size: 12px; color: {p['text_3']}; }}
    QLabel#statusItem[ok="true"] {{ color: {p['success']}; }}
    QLabel#statusMsg {{ font-family: {FONT_MONO}; font-size: 11px; color: {p['text_3']}; }}

    /* ── Cards / group boxes ─────────────────────────────── */
    QGroupBox {{
        background: {p['surface']};
        border: 1px solid {p['border_soft']};
        border-radius: 8px;
        margin-top: 24px; padding: 16px;
        font-size: 14px; font-weight: 600; color: {p['text']};
    }}
    QGroupBox::title {{
        /* Section header sitting above the card, iOS grouped-list style */
        subcontrol-origin: margin; subcontrol-position: top left;
        left: 2px; padding: 0 2px 7px 2px;
        color: {p['text_2']}; font-size: 12px; font-weight: 600; letter-spacing: 1px;
    }}
    QFrame#card {{
        background: {p['surface']};
        border: 1px solid {p['border_soft']};
        border-radius: 8px;
    }}
    QFrame#separator {{ background: {p['separator']}; border: none; max-height: 1px; }}

    /* ── Error / warning card ────────────────────────────── */
    QFrame#errorCard {{
        background: {p['surface']};
        border: 1px solid {p['danger']};
        border-left: 4px solid {p['danger']};
        border-radius: 12px;
    }}
    QFrame#errorCard[level="warning"] {{
        border: 1px solid {p['warning']};
        border-left: 4px solid {p['warning']};
    }}
    QLabel#errorCardIcon {{
        background: {p['danger']}; color: #ffffff;
        border-radius: 11px; font-weight: 700; font-size: 13px;
    }}
    QFrame#errorCard[level="warning"] QLabel#errorCardIcon {{
        background: {p['warning']};
    }}
    QLabel#errorCardHeadline {{
        font-size: 14px; font-weight: 600; color: {p['text']};
    }}
    QPushButton#errorCardToggle, QPushButton#errorCardClose {{
        background: transparent; border: 1px solid {p['border_soft']};
        border-radius: 7px; padding: 3px 6px;
        color: {p['text_2']}; font-size: 12px;
    }}
    QPushButton#errorCardToggle:hover, QPushButton#errorCardClose:hover {{
        background: {p['hover']};
    }}
    QTextEdit#errorCardDetail {{
        background: {p['surface_alt']};
        border: 1px solid {p['border_soft']};
        border-radius: 8px;
        color: {p['text_2']};
        font-family: {FONT_MONO};
        font-size: 12px;
    }}

    /* ── Drop zone ───────────────────────────────────────── */
    QFrame#dropZone {{
        background: {p['surface_alt']};
        border: 2px dashed {p['border']};
        border-radius: 12px;
    }}
    QFrame#dropZone:hover {{ border-color: {p['accent']}; }}
    QFrame#dropZone[dragActive="true"] {{
        border-color: {p['accent']}; background: {p['accent_soft']};
    }}
    QFrame#dropZone[dropState="ok"] {{
        border: 1px solid {p['success']}; background: {p['surface']};
    }}
    QFrame#dropZone[dropState="bad"] {{
        border: 1px solid {p['danger']}; background: {p['surface']};
    }}

    /* ── Buttons ─────────────────────────────────────────── */
    QPushButton {{
        background: {p['control']}; color: {p['text']};
        border: 1px solid {p['border']}; border-radius: 6px;
        padding: 7px 16px; font-size: 13px; font-weight: 500;
    }}
    QPushButton:hover {{ background: {p['hover']}; }}
    QPushButton:pressed {{ background: {p['control_alt']}; }}
    QPushButton:disabled {{ color: {p['text_3']}; background: {p['control_alt']};
                            border-color: {p['border_soft']}; }}
    QPushButton#primaryBtn {{
        background: {p['accent']}; color: {p['on_accent']};
        border: none; border-radius: 6px;
        padding: 9px 20px; font-size: 14px; font-weight: 600; letter-spacing: 0.5px;
    }}
    QPushButton#primaryBtn:hover {{ background: {p['accent_hi']}; }}
    QPushButton#primaryBtn:disabled {{ background: {p['control_alt']}; color: {p['text_3']}; }}
    QPushButton#ghostBtn {{
        background: transparent; border: 1px solid {p['border']};
        color: {p['text']}; border-radius: 8px; padding: 5px 12px; font-size: 13px;
    }}
    QPushButton#ghostBtn:hover {{ background: {p['hover']}; }}
    QPushButton#dangerBtn {{
        background: {p['danger']}; color: #ffffff; border: none;
        border-radius: 8px; padding: 7px 16px; font-weight: 600;
    }}

    /* ── Inputs ──────────────────────────────────────────── */
    QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox {{
        background: {p['control']}; color: {p['text']};
        border: 1px solid {p['border']}; border-radius: 6px;
        padding: 7px 10px; font-size: 13px;
        selection-background-color: {p['accent']}; selection-color: #ffffff;
    }}
    QLineEdit:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus {{
        border: 2px solid {p['accent']}; padding: 6px 9px;
    }}
    QLineEdit::placeholder {{ color: {p['text_3']}; }}
    QComboBox::drop-down {{ border: none; width: 22px; }}

    /* Spin steppers are deliberately left unstyled: styling any sub-control
       makes Qt stop drawing the native arrow glyphs, and CSS border-triangles
       do not render for ::up-arrow here — the result is invisible controls. */
    QComboBox QAbstractItemView {{
        background: {p['surface']}; color: {p['text']};
        border: 1px solid {p['border']}; border-radius: 8px;
        selection-background-color: {p['accent_soft']}; selection-color: {p['accent']};
        outline: none;
    }}

    QTextEdit {{
        background: {p['surface_alt']}; color: {p['text']};
        border: 1px solid {p['border_soft']}; border-radius: 10px;
        font-family: {FONT_MONO}; font-size: 12px; padding: 8px;
        selection-background-color: {p['accent']}; selection-color: #ffffff;
    }}

    QCheckBox {{ color: {p['text']}; font-size: 13px; spacing: 7px; }}
    QCheckBox::indicator {{
        width: 17px; height: 17px; border-radius: 5px;
        border: 1px solid {p['border']}; background: {p['control']};
    }}
    QCheckBox::indicator:checked {{ background: {p['accent']}; border-color: {p['accent']}; }}

    /* ── Tables ──────────────────────────────────────────── */
    QTableWidget {{
        background: {p['surface']}; color: {p['text']};
        gridline-color: {p['border_soft']};
        border: 1px solid {p['border_soft']}; border-radius: 10px;
        font-size: 13px; selection-background-color: {p['accent_soft']};
        selection-color: {p['text']};
    }}
    QHeaderView::section {{
        background: {p['surface_alt']}; color: {p['text_2']};
        border: none; border-bottom: 1px solid {p['border']};
        padding: 7px 6px; font-size: 12px; font-weight: 600;
    }}
    QTableWidget::item {{ padding: 5px; border: none; }}

    QTabWidget::pane {{
        border: 1px solid {p['border_soft']}; border-radius: 10px;
        background: {p['surface']}; top: -1px;
    }}
    QTabBar::tab {{
        background: transparent; color: {p['text_2']};
        padding: 7px 18px; font-size: 13px; font-weight: 500;
        border: none; margin-right: 4px; border-radius: 7px;
    }}
    QTabBar::tab:selected {{ background: {p['accent_soft']}; color: {p['accent']}; }}
    QTabBar::tab:hover:!selected {{ background: {p['hover']}; }}

    /* ── Sliders ─────────────────────────────────────────── */
    QSlider::groove:horizontal {{
        height: 4px; background: {p['track']}; border-radius: 2px;
    }}
    QSlider::sub-page:horizontal {{ background: {p['accent']}; border-radius: 2px; }}
    QSlider::handle:horizontal {{
        width: 16px; height: 16px; margin: -7px 0;
        background: #ffffff; border: 1px solid rgba(0,0,0,0.16);
        border-radius: 8px;
    }}
    QSlider::handle:horizontal:hover {{ background: {p['surface']}; }}

    QProgressBar {{
        border: none; border-radius: 3px; background: {p['track']};
        height: 6px; text-align: center; color: transparent;
    }}
    QProgressBar::chunk {{ background: {p['accent']}; border-radius: 3px; }}

    /* ── Scrollbars ──────────────────────────────────────── */
    QScrollBar:vertical {{
        background: transparent; width: 11px; margin: 2px;
    }}
    QScrollBar::handle:vertical {{
        background: {p['track']}; border-radius: 5px; min-height: 28px;
    }}
    QScrollBar::handle:vertical:hover {{ background: {p['text_3']}; }}
    QScrollBar::add-line, QScrollBar::sub-line {{ height: 0; width: 0; }}
    QScrollBar::add-page, QScrollBar::sub-page {{ background: transparent; }}
    QScrollBar:horizontal {{ background: transparent; height: 11px; margin: 2px; }}
    QScrollBar::handle:horizontal {{
        background: {p['track']}; border-radius: 5px; min-width: 28px;
    }}

    QStatusBar {{
        background: {p['sidebar']}; color: {p['text_2']};
        border-top: 1px solid {p['separator']}; font-size: 12px;
    }}
    QToolTip {{
        background: {p['surface']}; color: {p['text']};
        border: 1px solid {p['border']}; border-radius: 6px; padding: 5px 8px;
    }}
    """


# ── matplotlib fonts ──────────────────────────────────────────────────
# Qt reads FONT_UI from the system, so Chinese in the panels always had
# glyphs; matplotlib does not -- it ships DejaVu Sans, which has none, and
# draws every CJK character as an empty box. That is why the dynamic-shim
# current table came out as rows of rectangles where the axis labels should
# be. Put the first CJK face that is actually installed in front of the
# default stack, once, at import time.
_CJK_FONTS = (
    "Microsoft YaHei", "Microsoft YaHei UI", "SimHei", "PingFang SC",
    "Noto Sans CJK SC", "Noto Sans SC", "Source Han Sans SC",
    "Microsoft JhengHei", "Heiti SC", "SimSun",
)

#: The face matplotlib ended up with, or "" if the machine has no CJK font.
MPL_CJK_FONT = ""


def apply_mpl_fonts() -> str:
    """Point matplotlib at an installed CJK font. Returns the face used."""
    global MPL_CJK_FONT
    try:
        import matplotlib
        from matplotlib import font_manager
    except Exception:
        return ""
    installed = {f.name for f in font_manager.fontManager.ttflist}
    chosen = next((f for f in _CJK_FONTS if f in installed), "")
    if chosen:
        stack = list(matplotlib.rcParams["font.sans-serif"])
        matplotlib.rcParams["font.family"] = "sans-serif"
        matplotlib.rcParams["font.sans-serif"] = (
            [chosen] + [f for f in stack if f != chosen])
    # SimHei and several other CJK faces have no U+2212, so a negative tick
    # label would be the one box left on an otherwise fixed figure.
    matplotlib.rcParams["axes.unicode_minus"] = False
    MPL_CJK_FONT = chosen
    return chosen


apply_mpl_fonts()


def style_axes(ax, p, *, grid=True):
    """Apply the palette to a matplotlib Axes."""
    ax.set_facecolor(p["axes_bg"])
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(p["border"])
        ax.spines[side].set_linewidth(0.8)
    ax.tick_params(colors=p["text_2"], labelsize=8, length=3, width=0.8)
    if grid:
        ax.grid(True, color=p["grid"], linewidth=0.6, alpha=0.9)
        ax.set_axisbelow(True)
