"""Centralized visual theme definitions (colours, spacing, radii, and typography) for Portrait Plotter."""

from __future__ import annotations

from dataclasses import dataclass
import tkinter.font as tkfont


@dataclass(frozen=True)
class ThemePalette:
    name: str
    app_bg: str
    sidebar_bg: str
    card_bg: str
    raised_bg: str
    border: str
    text_primary: str
    text_secondary: str
    accent: str
    accent_hover: str
    accent_pressed: str
    success: str
    success_hover: str
    success_pressed: str
    success_text: str
    warning: str
    warning_text: str
    danger: str
    danger_hover: str
    danger_pressed: str
    focus_ring: str
    disabled_bg: str
    disabled_text: str
    input_bg: str
    canvas_bg: str
    slider_track: str
    toast_bg: str
    tooltip_bg: str
    badge_bg: str


DARK_THEME = ThemePalette(
    name="dark",
    app_bg="#0B1220",
    sidebar_bg="#0F1A2E",
    card_bg="#16233B",
    raised_bg="#1E2F4D",
    border="#2A3B5C",
    text_primary="#E8EEF9",
    text_secondary="#9FB0CC",
    accent="#2563EB",
    accent_hover="#1D4ED8",
    accent_pressed="#1E40AF",
    success="#15803D",
    success_hover="#166534",
    success_pressed="#14532D",
    success_text="#22C55E",
    warning="#F59E0B",
    warning_text="#1F1300",
    danger="#DC2626",
    danger_hover="#B91C1C",
    danger_pressed="#991B1B",
    focus_ring="#93C5FD",
    disabled_bg="#1E293B",
    disabled_text="#7B8AA5",
    input_bg="#0F1A2E",
    canvas_bg="#0B1220",
    slider_track="#2A3B5C",
    toast_bg="#16233B",
    tooltip_bg="#0F1A2E",
    badge_bg="#1E2F4D",
)

LIGHT_THEME = ThemePalette(
    name="light",
    app_bg="#F1F5F9",
    sidebar_bg="#FFFFFF",
    card_bg="#FFFFFF",
    raised_bg="#E2E8F0",
    border="#CBD5E1",
    text_primary="#0F172A",
    text_secondary="#475569",
    accent="#2563EB",
    accent_hover="#1D4ED8",
    accent_pressed="#1E40AF",
    success="#15803D",
    success_hover="#166534",
    success_pressed="#14532D",
    success_text="#15803D",
    warning="#F59E0B",
    warning_text="#1F1300",
    danger="#DC2626",
    danger_hover="#B91C1C",
    danger_pressed="#991B1B",
    focus_ring="#1D4ED8",
    disabled_bg="#E2E8F0",
    disabled_text="#475569",
    input_bg="#F8FAFC",
    canvas_bg="#E2E8F0",
    slider_track="#CBD5E1",
    toast_bg="#FFFFFF",
    tooltip_bg="#0F172A",
    badge_bg="#E2E8F0",
)

THEMES: dict[str, ThemePalette] = {
    "dark": DARK_THEME,
    "light": LIGHT_THEME,
}


# ---------- Layout & Component Metrics (8 px grid) ----------
WINDOW_DEFAULT_GEOMETRY = "1340x820"
WINDOW_MIN_WIDTH = 1100
WINDOW_MIN_HEIGHT = 720

SIDEBAR_WIDTH = 272
SIDEBAR_COLLAPSED_WIDTH = 64

NAV_ITEM_HEIGHT = 44
NAV_ITEM_RADIUS = 10
NAV_ITEM_GAP = 8
NAV_ACTIVE_BAR_WIDTH = 4

CARD_RADIUS = 12
CARD_PADDING = 16
CARD_GAP = 12

BUTTON_HEIGHT = 40
BUTTON_RADIUS = 10
ICON_BUTTON_SIZE = 36

INPUT_RADIUS = 8
INPUT_HEIGHT = 36
FOCUS_RING_WIDTH = 2

THUMB_WIDTH = 92
THUMB_HEIGHT = 64
THUMB_RADIUS = 10

STATUS_BAR_HEIGHT = 34

TOOLTIP_DELAY_MS = 400
TOAST_DURATION_MS = 4000


# ---------- Typography ----------
FONT_CANDIDATES = ("Segoe UI", "Inter", "Arial")
MONO_FAMILY = "Consolas"


def resolve_font_family(root=None) -> str:
    """Pick the first installed UI font from Segoe UI -> Inter -> Arial."""
    try:
        available = set(tkfont.families(root))
        for name in FONT_CANDIDATES:
            if name in available:
                return name
    except Exception:
        pass
    return "Segoe UI"


def get_fonts(family: str = "Segoe UI") -> dict[str, tuple]:
    """Return standardized font tuples for all UI roles."""
    return {
        "title": (family, 21, "bold"),
        "subtitle": (family, 10),
        "section": (family, 10, "bold"),
        "body": (family, 10),
        "body_bold": (family, 10, "bold"),
        "button": (family, 10, "bold"),
        "button_sm": (family, 9, "bold"),
        "caption": (family, 9),
        "caption_bold": (family, 9, "bold"),
        "sidebar_brand": (family, 10, "bold"),
        "sidebar_sub": (family, 9),
        "nav": (family, 9),
        "mono": (MONO_FAMILY, 10),
        "mono_sm": (MONO_FAMILY, 9),
        "mono_lg": (MONO_FAMILY, 13, "bold"),
    }
