"""Reusable rounded, theme-aware Tkinter widgets driven by theme.py."""

from __future__ import annotations

import ctypes
import sys
import tkinter as tk
import tkinter.font as tkfont
from typing import Callable

import theme as T


def enable_high_dpi():
    """Enable crisp high-DPI rendering on Windows before creating the Tk root."""
    if sys.platform != "win32":
        return
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass


def _rounded_rect_points(x1: float, y1: float, x2: float, y2: float, r: float) -> list[float]:
    r = max(0.0, min(r, (x2 - x1) / 2.0, (y2 - y1) / 2.0))
    return [
        x1 + r, y1,
        x1 + r, y1,
        x2 - r, y1,
        x2 - r, y1,
        x2, y1,
        x2, y1 + r,
        x2, y1 + r,
        x2, y2 - r,
        x2, y2 - r,
        x2, y2,
        x2 - r, y2,
        x2 - r, y2,
        x1 + r, y2,
        x1 + r, y2,
        x1, y2,
        x1, y2 - r,
        x1, y2 - r,
        x1, y1 + r,
        x1, y1 + r,
        x1, y1,
    ]


def draw_rounded_rect(
    canvas: tk.Canvas,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    radius: float,
    fill: str = "",
    outline: str = "",
    width: int = 1,
    tags: str | tuple[str, ...] = "",
) -> int:
    pts = _rounded_rect_points(x1, y1, x2, y2, radius)
    return canvas.create_polygon(
        pts,
        smooth=True,
        splinesteps=20,
        fill=fill,
        outline=outline,
        width=width if outline else 0,
        tags=tags,
    )


def _hex_to_rgb(h: str) -> tuple[int, int, int]:
    h = h.lstrip("#")
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


def _adjust_hex(h: str, delta: int) -> str:
    r, g, b = _hex_to_rgb(h)
    r = max(0, min(255, r + delta))
    g = max(0, min(255, g + delta))
    b = max(0, min(255, b + delta))
    return f"#{r:02X}{g:02X}{b:02X}"


def draw_arm_logo(canvas: tk.Canvas, size: int, pal: T.ThemePalette):
    """Draw a vector robot-arm + pen-nib icon inside the given square canvas."""
    canvas.delete("all")
    s = size
    draw_rounded_rect(canvas, 1, 1, s - 1, s - 1, 10, fill=pal.accent, outline="")
    # Base + articulated arm + pen nib
    canvas.create_line(s * 0.24, s * 0.78, s * 0.46, s * 0.78, fill="#FFFFFF", width=2.4, capstyle=tk.ROUND)
    canvas.create_line(s * 0.32, s * 0.78, s * 0.36, s * 0.46, fill="#FFFFFF", width=2.6, capstyle=tk.ROUND)
    canvas.create_line(s * 0.36, s * 0.46, s * 0.64, s * 0.28, fill="#FFFFFF", width=2.6, capstyle=tk.ROUND)
    canvas.create_line(s * 0.64, s * 0.28, s * 0.74, s * 0.56, fill="#FFFFFF", width=2.2, capstyle=tk.ROUND)
    # Joints
    for jx, jy in ((0.36, 0.46), (0.64, 0.28)):
        canvas.create_oval(
            s * jx - 2.6, s * jy - 2.6, s * jx + 2.6, s * jy + 2.6,
            fill="#FFFFFF", outline="",
        )
    # Pen tip
    canvas.create_polygon(
        s * 0.70, s * 0.56,
        s * 0.78, s * 0.56,
        s * 0.74, s * 0.74,
        fill="#E8EEF9", outline="",
    )


class Tooltip:
    """400 ms delayed floating tooltip matching the active theme."""

    def __init__(self, widget: tk.Widget, text_or_fn: str | Callable[[], str], theme_getter: Callable[[], T.ThemePalette]):
        self.widget = widget
        self.text_or_fn = text_or_fn
        self.theme_getter = theme_getter
        self._after_id: str | None = None
        self._tip_win: tk.Toplevel | None = None

        widget.bind("<Enter>", self._on_enter, add="+")
        widget.bind("<Leave>", self._on_leave, add="+")
        widget.bind("<ButtonPress>", self._on_leave, add="+")
        widget.bind("<Destroy>", self._on_leave, add="+")

    def _on_enter(self, _e=None):
        self._cancel()
        try:
            self._after_id = self.widget.after(T.TOOLTIP_DELAY_MS, self._show)
        except tk.TclError:
            pass

    def _on_leave(self, _e=None):
        self._cancel()
        self._hide()

    def _cancel(self):
        if self._after_id is not None:
            try:
                self.widget.after_cancel(self._after_id)
            except Exception:
                pass
            self._after_id = None

    def _hide(self):
        if self._tip_win is not None:
            try:
                self._tip_win.destroy()
            except Exception:
                pass
            self._tip_win = None

    def _show(self):
        self._after_id = None
        if self._tip_win is not None:
            return
        try:
            if not self.widget.winfo_exists() or not self.widget.winfo_viewable():
                return
        except tk.TclError:
            return

        txt = self.text_or_fn() if callable(self.text_or_fn) else self.text_or_fn
        if not txt:
            return

        pal = self.theme_getter()
        fg = "#E8EEF9" if pal.name == "light" else pal.text_primary
        bg = pal.tooltip_bg
        border = pal.border

        win = tk.Toplevel(self.widget)
        win.wm_overrideredirect(True)
        win.configure(bg=border)
        try:
            win.wm_attributes("-topmost", True)
        except Exception:
            pass

        inner = tk.Frame(win, bg=bg, padx=10, pady=6)
        inner.pack(padx=1, pady=1)
        tk.Label(
            inner,
            text=txt,
            bg=bg,
            fg=fg,
            font=(T.FONT_CANDIDATES[0], 9),
            justify=tk.LEFT,
            wraplength=280,
        ).pack()

        win.update_idletasks()
        wx = self.widget.winfo_rootx() + 12
        wy = self.widget.winfo_rooty() + self.widget.winfo_height() + 6
        sw = win.winfo_screenwidth()
        sh = win.winfo_screenheight()
        tw = win.winfo_reqwidth()
        th = win.winfo_reqheight()
        if wx + tw > sw - 12:
            wx = max(12, sw - tw - 12)
        if wy + th > sh - 12:
            wy = max(12, self.widget.winfo_rooty() - th - 6)
        win.wm_geometry(f"+{wx}+{wy}")
        self._tip_win = win


class RoundedButton(tk.Canvas):
    """Custom rounded button with hover, 1px press shift, 2px focus ring, and readable disabled state."""

    def __init__(
        self,
        master: tk.Widget,
        text: str = "",
        command: Callable[[], None] | None = None,
        variant: str = "primary",
        icon: str = "",
        height: int = T.BUTTON_HEIGHT,
        width: int | None = None,
        radius: int = T.BUTTON_RADIUS,
        fonts: dict[str, tuple] | None = None,
        pal: T.ThemePalette = T.DARK_THEME,
        parent_bg: str | None = None,
        state: str = tk.NORMAL,
        tooltip: str | Callable[[], str] | None = None,
    ):
        self._pal = pal
        self._parent_bg = parent_bg or pal.card_bg
        self._fonts = fonts or T.get_fonts()
        self._text = text
        self._icon = icon
        self._command = command
        self._variant = variant
        self._radius = radius
        self._height = height
        self._explicit_width = width
        self._state = state
        self._hovered = False
        self._pressed = False
        self._focused = False

        init_h = T.ICON_BUTTON_SIZE if variant == "icon" else height
        self._height = init_h
        init_w = width or self._measure_min_width()

        super().__init__(
            master,
            width=init_w,
            height=init_h,
            bg=self._parent_bg,
            highlightthickness=0,
            bd=0,
            takefocus=1 if state != tk.DISABLED else 0,
            cursor="hand2" if state != tk.DISABLED else "arrow",
        )

        self.bind("<Configure>", lambda _e: self._redraw())
        self.bind("<Enter>", self._on_enter)
        self.bind("<Leave>", self._on_leave)
        self.bind("<ButtonPress-1>", self._on_press)
        self.bind("<ButtonRelease-1>", self._on_release)
        self.bind("<FocusIn>", self._on_focus_in)
        self.bind("<FocusOut>", self._on_focus_out)
        self.bind("<Return>", self._on_activate_key)
        self.bind("<space>", self._on_activate_key)

        if tooltip:
            Tooltip(self, tooltip, lambda: self._pal)
        self._redraw()

    def _measure_min_width(self) -> int:
        if self._variant == "icon":
            return T.ICON_BUTTON_SIZE
        label = f"{self._icon}  {self._text}".strip() if (self._icon and self._text) else (self._icon or self._text)
        font = self._fonts["button"] if self._height >= 38 else self._fonts["button_sm"]
        try:
            tw = tkfont.Font(font=font).measure(label)
        except Exception:
            tw = len(label) * 9
        return max(64, tw + 28)

    def apply_theme(self, pal: T.ThemePalette, parent_bg: str | None = None, fonts: dict[str, tuple] | None = None):
        self._pal = pal
        if parent_bg is not None:
            self._parent_bg = parent_bg
        if fonts is not None:
            self._fonts = fonts
        super().configure(bg=self._parent_bg)
        self._redraw()

    def cget(self, key: str):
        if key == "state":
            return self._state
        if key == "text":
            return self._text
        return super().cget(key)

    def configure(self, cnf=None, **kw):
        if cnf:
            kw.update(cnf)
        redraw = False
        if "state" in kw:
            self._state = kw.pop("state")
            is_dis = self._state == tk.DISABLED
            super().configure(
                takefocus=0 if is_dis else 1,
                cursor="arrow" if is_dis else "hand2",
            )
            if is_dis:
                self._hovered = False
                self._pressed = False
                self._focused = False
            redraw = True
        if "text" in kw:
            self._text = kw.pop("text")
            if self._explicit_width is None:
                super().configure(width=self._measure_min_width())
            redraw = True
        if "icon" in kw:
            self._icon = kw.pop("icon")
            if self._explicit_width is None:
                super().configure(width=self._measure_min_width())
            redraw = True
        if "width" in kw:
            self._explicit_width = kw["width"]
            redraw = True
        if "variant" in kw:
            self._variant = kw.pop("variant")
            redraw = True
        if "command" in kw:
            self._command = kw.pop("command")
        if "bg" in kw:
            self._parent_bg = kw["bg"]
            redraw = True
        if kw:
            super().configure(**kw)
        if redraw:
            self._redraw()

    config = configure

    def _on_enter(self, _e=None):
        if self._state == tk.DISABLED:
            return
        self._hovered = True
        self._redraw()

    def _on_leave(self, _e=None):
        self._hovered = False
        if self._pressed:
            self._pressed = False
        self._redraw()

    def _on_press(self, _e=None):
        if self._state == tk.DISABLED:
            return
        self.focus_set()
        self._pressed = True
        self._redraw()

    def _on_release(self, event=None):
        was_pressed = self._pressed
        self._pressed = False
        self._redraw()
        if was_pressed and self._state != tk.DISABLED and self._command is not None:
            if event is None or (0 <= event.x <= self.winfo_width() and 0 <= event.y <= self.winfo_height()):
                self._command()

    def _on_focus_in(self, _e=None):
        if self._state != tk.DISABLED:
            self._focused = True
            self._redraw()

    def _on_focus_out(self, _e=None):
        self._focused = False
        self._redraw()

    def _on_activate_key(self, _e=None):
        if self._state != tk.DISABLED and self._command is not None:
            self._command()

    def _resolve_colors(self) -> tuple[str, str, str]:
        p = self._pal
        if self._state == tk.DISABLED:
            if self._variant == "tertiary":
                return self._parent_bg, "", p.disabled_text
            return p.disabled_bg, p.border, p.disabled_text

        if self._variant == "primary":
            fill = p.accent_pressed if self._pressed else (p.accent_hover if self._hovered else p.accent)
            return fill, "", "#FFFFFF"
        if self._variant == "success":
            fill = p.success_pressed if self._pressed else (p.success_hover if self._hovered else p.success)
            return fill, "", "#FFFFFF"
        if self._variant == "danger":
            fill = p.danger_pressed if self._pressed else (p.danger_hover if self._hovered else p.danger)
            return fill, "", "#FFFFFF"
        if self._variant == "secondary":
            fill = _adjust_hex(p.raised_bg, -8) if self._pressed else (p.raised_bg if self._hovered else self._parent_bg)
            return fill, p.border, p.text_primary
        if self._variant == "icon":
            fill = _adjust_hex(p.raised_bg, -8) if self._pressed else (p.raised_bg if self._hovered else p.card_bg)
            return fill, p.border, p.text_primary
        # tertiary
        return self._parent_bg, "", p.accent_hover if self._hovered else p.accent

    def _redraw(self):
        self.delete("all")
        w = max(self.winfo_width(), self._explicit_width or (T.ICON_BUTTON_SIZE if self._variant == "icon" else 80))
        h = max(self.winfo_height(), self._height)
        fill, outline, fg = self._resolve_colors()

        pad = 2
        y_shift = 1 if (self._pressed and self._state != tk.DISABLED) else 0
        if self._variant != "tertiary":
            draw_rounded_rect(
                self,
                pad,
                pad + y_shift,
                w - pad,
                h - pad - (0 if y_shift else 1),
                self._radius,
                fill=fill,
                outline=outline,
                width=1 if outline else 0,
            )
        if self._focused and self._state != tk.DISABLED:
            draw_rounded_rect(
                self,
                1,
                1,
                w - 1,
                h - 1,
                self._radius + 1,
                fill="",
                outline=self._pal.focus_ring,
                width=T.FOCUS_RING_WIDTH,
            )

        label = f"{self._icon}  {self._text}".strip() if (self._icon and self._text) else (self._icon or self._text)
        font = self._fonts["button"] if self._height >= 38 else self._fonts["button_sm"]
        if self._variant == "tertiary" and self._hovered and self._state != tk.DISABLED:
            font = (font[0], font[1], "underline")
        self.create_text(w / 2, h / 2 + y_shift, text=label, fill=fg, font=font, anchor="center")


class RoundedCard(tk.Frame):
    """Flat rounded card container with 1px border, optional uppercase section label, and 16-20px padding."""

    def __init__(
        self,
        master: tk.Widget,
        title: str = "",
        pal: T.ThemePalette = T.DARK_THEME,
        parent_bg: str | None = None,
        fonts: dict[str, tuple] | None = None,
        padding: int = T.CARD_PADDING,
        radius: int = T.CARD_RADIUS,
        auto_height: bool = True,
    ):
        self._pal = pal
        self._parent_bg = parent_bg or pal.app_bg
        self._fonts = fonts or T.get_fonts()
        self._radius = radius
        self._padding = padding
        self._title_text = title
        self._auto_height = auto_height

        super().__init__(master, bg=self._parent_bg, bd=0, highlightthickness=0)
        self._canvas = tk.Canvas(self, bg=self._parent_bg, bd=0, highlightthickness=0)
        self._canvas.pack(fill=tk.BOTH, expand=True)

        self.inner = tk.Frame(self._canvas, bg=pal.card_bg, padx=padding, pady=padding)
        self._win_id = self._canvas.create_window((1, 1), window=self.inner, anchor="nw")

        self.title_lbl: tk.Label | None = None
        if title:
            self.title_lbl = tk.Label(
                self.inner,
                text=title.upper(),
                bg=pal.card_bg,
                fg=pal.text_secondary,
                font=self._fonts["section"],
                anchor="w",
            )
            self.title_lbl.pack(fill=tk.X, pady=(0, 10))

        self.body = tk.Frame(self.inner, bg=pal.card_bg)
        self.body.pack(fill=tk.BOTH, expand=True)

        self.inner.bind("<Configure>", self._sync_height)
        self._canvas.bind("<Configure>", self._on_canvas_configure)

    def _sync_height(self, _e=None):
        if self._auto_height:
            req_h = max(40, self.inner.winfo_reqheight() + 2)
            if int(self._canvas.cget("height") or 0) != req_h:
                self._canvas.configure(height=req_h)
        self._redraw_bg()

    def _on_canvas_configure(self, event):
        w = max(40, event.width - 2)
        self._canvas.itemconfigure(self._win_id, width=w)
        if not self._auto_height:
            self._canvas.itemconfigure(self._win_id, height=max(40, event.height - 2))
        self._redraw_bg()

    def _redraw_bg(self):
        self._canvas.delete("card_bg")
        w = self._canvas.winfo_width()
        h = self._canvas.winfo_height()
        if w < 10 or h < 10:
            return
        draw_rounded_rect(
            self._canvas,
            1,
            1,
            w - 1,
            h - 1,
            self._radius,
            fill=self._pal.card_bg,
            outline=self._pal.border,
            width=1,
            tags="card_bg",
        )
        self._canvas.tag_lower("card_bg")

    def apply_theme(self, pal: T.ThemePalette, parent_bg: str | None = None, fonts: dict[str, tuple] | None = None):
        self._pal = pal
        if parent_bg is not None:
            self._parent_bg = parent_bg
        if fonts is not None:
            self._fonts = fonts
        super().configure(bg=self._parent_bg)
        self._canvas.configure(bg=self._parent_bg)
        self.inner.configure(bg=pal.card_bg)
        self.body.configure(bg=pal.card_bg)
        if self.title_lbl is not None:
            self.title_lbl.configure(bg=pal.card_bg, fg=pal.text_secondary, font=self._fonts["section"])
        self._redraw_bg()


class LabeledInput(tk.Frame):
    """Input field with label above, rounded 1px border, unit suffix inside, focus/error states."""

    def __init__(
        self,
        master: tk.Widget,
        label: str,
        variable: tk.Variable,
        unit: str = "",
        pal: T.ThemePalette = T.DARK_THEME,
        parent_bg: str | None = None,
        fonts: dict[str, tuple] | None = None,
        mono: bool = False,
        tooltip: str = "",
        width: int | None = None,
    ):
        self._pal = pal
        self._parent_bg = parent_bg or pal.card_bg
        self._fonts = fonts or T.get_fonts()
        self._mono = mono
        self._focused = False
        self._error_msg = ""

        super().__init__(master, bg=self._parent_bg)

        self.label_widget = tk.Label(
            self,
            text=label,
            bg=self._parent_bg,
            fg=pal.text_secondary,
            font=self._fonts["caption_bold"],
            anchor="w",
        )
        self.label_widget.pack(fill=tk.X, pady=(0, 4))

        self._box = tk.Canvas(
            self,
            height=T.INPUT_HEIGHT,
            width=width or 140,
            bg=self._parent_bg,
            bd=0,
            highlightthickness=0,
        )
        self._box.pack(fill=tk.X)

        self._inner = tk.Frame(self._box, bg=pal.input_bg)
        self._win_id = self._box.create_window((6, 4), window=self._inner, anchor="nw")

        entry_font = self._fonts["mono"] if mono else self._fonts["body"]
        self.entry = tk.Entry(
            self._inner,
            textvariable=variable,
            bg=pal.input_bg,
            fg=pal.text_primary,
            insertbackground=pal.text_primary,
            disabledbackground=pal.disabled_bg,
            disabledforeground=pal.disabled_text,
            relief=tk.FLAT,
            bd=0,
            font=entry_font,
        )
        self.entry.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(4, 4))

        self.unit_lbl: tk.Label | None = None
        if unit:
            self.unit_lbl = tk.Label(
                self._inner,
                text=unit,
                bg=pal.input_bg,
                fg=pal.text_secondary,
                font=self._fonts["caption_bold"],
            )
            self.unit_lbl.pack(side=tk.RIGHT, padx=(0, 6))

        self.error_lbl = tk.Label(
            self,
            text="",
            bg=self._parent_bg,
            fg=pal.danger,
            font=self._fonts["caption"],
            anchor="w",
        )

        self.entry.bind("<FocusIn>", self._on_focus_in, add="+")
        self.entry.bind("<FocusOut>", self._on_focus_out, add="+")
        self._box.bind("<Configure>", self._on_box_configure)

        if tooltip:
            Tooltip(self.entry, tooltip, lambda: self._pal)

    def _on_focus_in(self, _e=None):
        self._focused = True
        self._redraw_border()

    def _on_focus_out(self, _e=None):
        self._focused = False
        self._redraw_border()

    def _on_box_configure(self, event):
        w = max(24, event.width - 12)
        h = max(20, event.height - 8)
        self._box.itemconfigure(self._win_id, width=w, height=h)
        self._redraw_border()

    def _redraw_border(self):
        self._box.delete("input_bg")
        w = self._box.winfo_width()
        h = self._box.winfo_height()
        if w < 10 or h < 10:
            return
        p = self._pal
        outline = p.danger if self._error_msg else (p.accent if self._focused else p.border)
        fill = p.disabled_bg if str(self.entry.cget("state")) == "disabled" else p.input_bg
        draw_rounded_rect(
            self._box,
            1,
            1,
            w - 1,
            h - 1,
            T.INPUT_RADIUS,
            fill=fill,
            outline=outline,
            width=2 if (self._focused or self._error_msg) else 1,
            tags="input_bg",
        )
        self._box.tag_lower("input_bg")

    def set_error(self, message: str = ""):
        self._error_msg = message
        if message:
            self.error_lbl.configure(text=message)
            if not self.error_lbl.winfo_ismapped():
                self.error_lbl.pack(fill=tk.X, pady=(3, 0))
        else:
            if self.error_lbl.winfo_ismapped():
                self.error_lbl.pack_forget()
        self._redraw_border()

    def apply_theme(self, pal: T.ThemePalette, parent_bg: str | None = None, fonts: dict[str, tuple] | None = None):
        self._pal = pal
        if parent_bg is not None:
            self._parent_bg = parent_bg
        if fonts is not None:
            self._fonts = fonts
        super().configure(bg=self._parent_bg)
        self.label_widget.configure(bg=self._parent_bg, fg=pal.text_secondary, font=self._fonts["caption_bold"])
        self._box.configure(bg=self._parent_bg)
        self._inner.configure(bg=pal.input_bg)
        self.entry.configure(
            bg=pal.input_bg,
            fg=pal.text_primary,
            insertbackground=pal.text_primary,
            disabledbackground=pal.disabled_bg,
            disabledforeground=pal.disabled_text,
            font=self._fonts["mono"] if self._mono else self._fonts["body"],
        )
        if self.unit_lbl is not None:
            self.unit_lbl.configure(bg=pal.input_bg, fg=pal.text_secondary, font=self._fonts["caption_bold"])
        self.error_lbl.configure(bg=self._parent_bg, fg=pal.danger, font=self._fonts["caption"])
        self._redraw_border()


class RoundedSlider(tk.Canvas):
    """Rounded slider with accent progress track, round thumb, and live value bubble."""

    def __init__(
        self,
        master: tk.Widget,
        variable: tk.DoubleVar,
        from_: float = 80.0,
        to: float = 140.0,
        unit: str = "mm",
        pal: T.ThemePalette = T.DARK_THEME,
        parent_bg: str | None = None,
        fonts: dict[str, tuple] | None = None,
        tooltip: str = "",
    ):
        self._var = variable
        self._from = float(from_)
        self._to = float(to)
        self._unit = unit
        self._pal = pal
        self._parent_bg = parent_bg or pal.card_bg
        self._fonts = fonts or T.get_fonts()
        self._focused = False
        self._dragging = False

        super().__init__(
            master,
            height=54,
            bg=self._parent_bg,
            bd=0,
            highlightthickness=0,
            takefocus=1,
            cursor="hand2",
        )
        self.bind("<Configure>", lambda _e: self._redraw())
        self.bind("<ButtonPress-1>", self._on_drag)
        self.bind("<B1-Motion>", self._on_drag)
        self.bind("<ButtonRelease-1>", self._on_release)
        self.bind("<Left>", lambda _e: self._nudge(-1))
        self.bind("<Right>", lambda _e: self._nudge(1))
        self.bind("<FocusIn>", lambda _e: self._set_focus(True))
        self.bind("<FocusOut>", lambda _e: self._set_focus(False))
        self._var.trace_add("write", lambda *_a: self._redraw())
        if tooltip:
            Tooltip(self, tooltip, lambda: self._pal)

    def _set_focus(self, val: bool):
        self._focused = val
        self._redraw()

    def _nudge(self, step: float):
        try:
            cur = float(self._var.get())
        except Exception:
            cur = self._from
        nxt = max(self._from, min(self._to, round(cur + step)))
        self._var.set(nxt)

    def _on_drag(self, event):
        self._dragging = True
        self.focus_set()
        w = max(80, self.winfo_width())
        pad = 22
        frac = (event.x - pad) / max(1, w - 2 * pad)
        frac = max(0.0, min(1.0, frac))
        val = round(self._from + frac * (self._to - self._from))
        self._var.set(float(val))

    def _on_release(self, _e=None):
        self._dragging = False
        self._redraw()

    def _redraw(self):
        self.delete("all")
        w = max(120, self.winfo_width())
        pad = 22
        track_y = 38
        try:
            val = float(self._var.get())
        except Exception:
            val = self._from
        val = max(self._from, min(self._to, val))
        frac = (val - self._from) / max(1e-6, self._to - self._from)
        cx = pad + frac * (w - 2 * pad)

        p = self._pal
        # Track background
        draw_rounded_rect(self, pad, track_y - 3, w - pad, track_y + 3, 3, fill=p.slider_track, outline="")
        # Active track
        if cx > pad + 2:
            draw_rounded_rect(self, pad, track_y - 3, cx, track_y + 3, 3, fill=p.accent, outline="")

        # Value bubble above thumb
        bubble_txt = f"{val:.0f} {self._unit}".strip()
        bw = max(48, len(bubble_txt) * 7 + 14)
        bx1 = max(2, min(w - bw - 2, cx - bw / 2))
        draw_rounded_rect(self, bx1, 2, bx1 + bw, 22, 7, fill=p.raised_bg, outline=p.border, width=1)
        self.create_text(bx1 + bw / 2, 12, text=bubble_txt, fill=p.text_primary, font=self._fonts["caption_bold"])

        # Thumb + focus ring
        if self._focused:
            self.create_oval(cx - 10, track_y - 10, cx + 10, track_y + 10, fill="", outline=p.focus_ring, width=2)
        self.create_oval(cx - 8, track_y - 8, cx + 8, track_y + 8, fill=p.accent, outline="#FFFFFF", width=2)

    def apply_theme(self, pal: T.ThemePalette, parent_bg: str | None = None, fonts: dict[str, tuple] | None = None):
        self._pal = pal
        if parent_bg is not None:
            self._parent_bg = parent_bg
        if fonts is not None:
            self._fonts = fonts
        super().configure(bg=self._parent_bg)
        self._redraw()


class ToggleSwitch(tk.Canvas):
    """Rounded pill toggle switch paired with readable label."""

    def __init__(
        self,
        master: tk.Widget,
        text: str,
        variable: tk.BooleanVar,
        command: Callable[[], None] | None = None,
        pal: T.ThemePalette = T.DARK_THEME,
        parent_bg: str | None = None,
        fonts: dict[str, tuple] | None = None,
        tooltip: str = "",
    ):
        self._text = text
        self._var = variable
        self._command = command
        self._pal = pal
        self._parent_bg = parent_bg or pal.card_bg
        self._fonts = fonts or T.get_fonts()
        self._focused = False

        super().__init__(
            master,
            height=30,
            bg=self._parent_bg,
            bd=0,
            highlightthickness=0,
            takefocus=1,
            cursor="hand2",
        )
        self.bind("<Configure>", lambda _e: self._redraw())
        self.bind("<Button-1>", self._toggle)
        self.bind("<space>", self._toggle)
        self.bind("<Return>", self._toggle)
        self.bind("<FocusIn>", lambda _e: self._set_focus(True))
        self.bind("<FocusOut>", lambda _e: self._set_focus(False))
        self._var.trace_add("write", lambda *_a: self._redraw())
        if tooltip:
            Tooltip(self, tooltip, lambda: self._pal)

    def _set_focus(self, val: bool):
        self._focused = val
        self._redraw()

    def _toggle(self, _e=None):
        self.focus_set()
        self._var.set(not bool(self._var.get()))
        if self._command is not None:
            self._command()

    def _redraw(self):
        self.delete("all")
        p = self._pal
        on = bool(self._var.get())
        h = max(30, self.winfo_height())
        cy = h / 2
        sw_x1, sw_y1, sw_x2, sw_y2 = 4, cy - 11, 44, cy + 11
        if self._focused:
            draw_rounded_rect(self, sw_x1 - 2, sw_y1 - 2, sw_x2 + 2, sw_y2 + 2, 13, fill="", outline=p.focus_ring, width=2)
        track_fill = p.accent if on else p.raised_bg
        track_outline = "" if on else p.border
        draw_rounded_rect(self, sw_x1, sw_y1, sw_x2, sw_y2, 11, fill=track_fill, outline=track_outline, width=1)
        knob_cx = 33 if on else 15
        self.create_oval(knob_cx - 8, cy - 8, knob_cx + 8, cy + 8, fill="#FFFFFF", outline="")
        self.create_text(54, cy, text=self._text, fill=p.text_primary, font=self._fonts["body"], anchor="w")

    def apply_theme(self, pal: T.ThemePalette, parent_bg: str | None = None, fonts: dict[str, tuple] | None = None):
        self._pal = pal
        if parent_bg is not None:
            self._parent_bg = parent_bg
        if fonts is not None:
            self._fonts = fonts
        super().configure(bg=self._parent_bg)
        self._redraw()


class StatusChip(tk.Canvas):
    """Pill badge with coloured status dot and text (Ready, Working, Error, Offline, Connected)."""

    def __init__(
        self,
        master: tk.Widget,
        text: str = "Ready",
        tone: str = "neutral",
        pal: T.ThemePalette = T.DARK_THEME,
        parent_bg: str | None = None,
        fonts: dict[str, tuple] | None = None,
    ):
        self._text = text
        self._tone = tone
        self._pal = pal
        self._parent_bg = parent_bg or pal.app_bg
        self._fonts = fonts or T.get_fonts()
        super().__init__(master, height=28, width=140, bg=self._parent_bg, bd=0, highlightthickness=0)
        self._redraw()

    def set_status(self, text: str, tone: str = "neutral"):
        self._text = text
        self._tone = tone
        self._redraw()

    def _redraw(self):
        self.delete("all")
        p = self._pal
        dot_map = {
            "success": p.success_text,
            "warning": p.warning,
            "danger": p.danger,
            "accent": p.accent,
            "neutral": p.text_secondary,
        }
        dot_col = dot_map.get(self._tone, p.text_secondary)
        bg = p.raised_bg
        fg = p.text_primary
        try:
            tw = tkfont.Font(font=self._fonts["caption_bold"]).measure(self._text)
        except Exception:
            tw = len(self._text) * 8
        w = max(84, tw + 38)
        super().configure(width=w)
        draw_rounded_rect(self, 1, 1, w - 1, 27, 13, fill=bg, outline=p.border, width=1)
        self.create_oval(11, 10, 19, 18, fill=dot_col, outline="")
        self.create_text(25, 14, text=self._text, fill=fg, font=self._fonts["caption_bold"], anchor="w")

    def apply_theme(self, pal: T.ThemePalette, parent_bg: str | None = None, fonts: dict[str, tuple] | None = None):
        self._pal = pal
        if parent_bg is not None:
            self._parent_bg = parent_bg
        if fonts is not None:
            self._fonts = fonts
        super().configure(bg=self._parent_bg)
        self._redraw()


class SegmentedControl(tk.Canvas):
    """Pill-style segmented tab switcher."""

    def __init__(
        self,
        master: tk.Widget,
        options: list[tuple[str, str]],
        variable: tk.StringVar,
        command: Callable[[], None] | None = None,
        pal: T.ThemePalette = T.DARK_THEME,
        parent_bg: str | None = None,
        fonts: dict[str, tuple] | None = None,
    ):
        self._tabs = options
        self._var = variable
        self._command = command
        self._pal = pal
        self._parent_bg = parent_bg or pal.card_bg
        self._fonts = fonts or T.get_fonts()
        self._tab_w = 88
        total_w = self._tab_w * len(options) + 6

        super().__init__(
            master,
            width=total_w,
            height=34,
            bg=self._parent_bg,
            bd=0,
            highlightthickness=0,
            cursor="hand2",
        )
        self.bind("<Button-1>", self._on_click)
        self._var.trace_add("write", lambda *_a: self._redraw())
        self._redraw()

    def _on_click(self, event):
        idx = int((event.x - 3) // self._tab_w)
        if 0 <= idx < len(self._tabs):
            key = self._tabs[idx][0]
            if self._var.get() != key:
                self._var.set(key)
                if self._command:
                    self._command()

    def _redraw(self):
        self.delete("all")
        p = self.pal if hasattr(self, "pal") else self._pal
        w = self._tab_w * len(self._tabs) + 6
        h = 34
        draw_rounded_rect(self, 1, 1, w - 1, h - 1, 10, fill=p.input_bg, outline=p.border, width=1)
        cur = self._var.get()
        for idx, (key, label) in enumerate(self._tabs):
            x1 = 3 + idx * self._tab_w
            x2 = x1 + self._tab_w
            active = key == cur
            if active:
                draw_rounded_rect(self, x1, 3, x2, h - 3, 8, fill=p.accent, outline="")
                fg = "#FFFFFF"
            else:
                fg = p.text_secondary
            self.create_text((x1 + x2) / 2, h / 2, text=label, fill=fg, font=self._fonts["caption_bold"])

    def apply_theme(self, pal: T.ThemePalette, parent_bg: str | None = None, fonts: dict[str, tuple] | None = None):
        self._pal = pal
        if parent_bg is not None:
            self._parent_bg = parent_bg
        if fonts is not None:
            self._fonts = fonts
        super().configure(bg=self._parent_bg)
        self._redraw()


class SidebarNavItem(tk.Canvas):
    """44px rounded sidebar item with normal/hover/active/done/locked states and collapsible rail mode."""

    def __init__(
        self,
        master: tk.Widget,
        key: str,
        icon: str,
        label: str,
        step_num: str = "",
        command: Callable[[str], None] | None = None,
        pal: T.ThemePalette = T.DARK_THEME,
        fonts: dict[str, tuple] | None = None,
    ):
        self.key = key
        self._icon = icon
        self._label = label
        self._step_num = step_num
        self._command = command
        self._pal = pal
        self._fonts = fonts or T.get_fonts()
        self._state = "normal"  # normal | active | done | locked
        self._active = False
        self._done = False
        self._locked = False
        self._lock_reason = ""
        self._hovered = False
        self._focused = False
        self._collapsed = False

        super().__init__(
            master,
            height=T.NAV_ITEM_HEIGHT,
            width=T.SIDEBAR_WIDTH - 16,
            bg=pal.sidebar_bg,
            bd=0,
            highlightthickness=0,
            takefocus=1,
            cursor="hand2",
        )
        self.bind("<Configure>", lambda _e: self._redraw())
        self.bind("<Enter>", lambda _e: self._set_hover(True))
        self.bind("<Leave>", lambda _e: self._set_hover(False))
        self.bind("<Button-1>", self._on_click)
        self.bind("<FocusIn>", lambda _e: self._set_focus(True))
        self.bind("<FocusOut>", lambda _e: self._set_focus(False))
        self.bind("<Return>", self._on_click)
        self.bind("<space>", self._on_click)

        Tooltip(self, self._tooltip_text, lambda: self._pal)

    def _tooltip_text(self) -> str:
        if self._locked and self._lock_reason:
            return self._lock_reason
        if self._collapsed:
            return f"{self._step_num} {self._label}".strip()
        return ""

    def set_collapsed(self, collapsed: bool):
        self._collapsed = collapsed
        self._redraw()

    def set_flags(self, active: bool = False, done: bool = False, locked: bool = False, lock_reason: str = ""):
        self._active = active
        self._done = done
        self._locked = locked
        self._lock_reason = lock_reason
        super().configure(cursor="arrow" if locked else "hand2")
        self._redraw()

    def _set_hover(self, val: bool):
        self._hovered = val
        self._redraw()

    def _set_focus(self, val: bool):
        self._focused = val
        self._redraw()

    def _on_click(self, _e=None):
        self.focus_set()
        if self._command is not None:
            self._command(self.key)

    def _redraw(self):
        self.delete("all")
        p = self._pal
        w = max(44, self.winfo_width())
        h = T.NAV_ITEM_HEIGHT

        if self._active:
            bg = p.raised_bg
            fg = "#FFFFFF" if p.name == "dark" else p.text_primary
        elif self._hovered and not self._locked:
            bg = p.raised_bg
            fg = p.text_primary
        else:
            bg = p.sidebar_bg
            fg = p.disabled_text if self._locked else p.text_secondary

        if bg != p.sidebar_bg:
            draw_rounded_rect(self, 1, 1, w - 1, h - 1, T.NAV_ITEM_RADIUS, fill=bg, outline="")

        if self._active:
            draw_rounded_rect(self, 2, 8, 2 + T.NAV_ACTIVE_BAR_WIDTH, h - 8, 2, fill=p.accent, outline="")

        if self._focused:
            draw_rounded_rect(self, 1, 1, w - 1, h - 1, T.NAV_ITEM_RADIUS, fill="", outline=p.focus_ring, width=2)

        if self._collapsed:
            self.create_text(w / 2, h / 2, text=self._icon, fill=fg, font=(self._fonts["nav"][0], 13))
            if self._done:
                self.create_oval(w - 13, 8, w - 6, 15, fill=p.success_text, outline="")
            elif self._locked:
                self.create_text(w - 10, 12, text="🔒", fill=p.disabled_text, font=(self._fonts["caption"][0], 7))
            return

        prefix = f"{self._step_num} " if self._step_num else ""
        icon_font = (self._fonts["caption"][0], 9)
        lbl_font = (self._fonts["nav"][0], self._fonts["nav"][1], "bold") if self._active else self._fonts["nav"]
        self.create_text(18, h / 2, text=self._icon, fill=fg, font=icon_font, anchor="center")
        self.create_text(33, h / 2, text=f"{prefix}{self._label}", fill=fg, font=lbl_font, anchor="w")

        if self._locked:
            self.create_text(w - 10, h / 2, text="🔒", fill=p.disabled_text, font=self._fonts["caption"], anchor="e")
        elif self._done:
            draw_rounded_rect(self, w - 26, h / 2 - 9, w - 8, h / 2 + 9, 9, fill=p.success, outline="")
            self.create_text(w - 17, h / 2, text="✓", fill="#FFFFFF", font=self._fonts["caption_bold"])

    def apply_theme(self, pal: T.ThemePalette, fonts: dict[str, tuple] | None = None):
        self._pal = pal
        if fonts is not None:
            self._fonts = fonts
        super().configure(bg=pal.sidebar_bg)
        self._redraw()


class ToastManager:
    """Non-blocking toast notifications anchored at the bottom-right of the main window."""

    def __init__(self, root: tk.Tk, theme_getter: Callable[[], T.ThemePalette], fonts_getter: Callable[[], dict[str, tuple]]):
        self.root = root
        self.theme_getter = theme_getter
        self.fonts_getter = fonts_getter
        self._container = tk.Frame(root, bg=theme_getter().app_bg)
        self._toasts: list[tuple[tk.Frame, str | None]] = []

    def show(self, message: str, level: str = "info"):
        pal = self.theme_getter()
        fonts = self.fonts_getter()
        self._container.configure(bg=pal.app_bg)

        stripe_map = {
            "success": pal.success_text,
            "warning": pal.warning,
            "error": pal.danger,
            "info": pal.accent,
        }
        icon_map = {
            "success": "✓",
            "warning": "!",
            "error": "✕",
            "info": "i",
        }
        stripe = stripe_map.get(level, pal.accent)
        icon = icon_map.get(level, "i")

        outer = tk.Frame(self._container, bg=pal.border, padx=1, pady=1)
        card = tk.Frame(outer, bg=pal.toast_bg, padx=12, pady=9)
        card.pack(fill=tk.BOTH, expand=True)

        tk.Frame(card, bg=stripe, width=4).pack(side=tk.LEFT, fill=tk.Y, padx=(0, 10))
        tk.Label(card, text=icon, bg=pal.toast_bg, fg=stripe, font=fonts["body_bold"]).pack(side=tk.LEFT, padx=(0, 8))
        tk.Label(
            card,
            text=message,
            bg=pal.toast_bg,
            fg=pal.text_primary,
            font=fonts["caption_bold"],
            wraplength=280,
            justify=tk.LEFT,
        ).pack(side=tk.LEFT, fill=tk.X, expand=True)

        btn_close = tk.Label(
            card,
            text="✕",
            bg=pal.toast_bg,
            fg=pal.text_secondary,
            font=fonts["caption_bold"],
            cursor="hand2",
            padx=4,
        )
        btn_close.pack(side=tk.RIGHT, padx=(8, 0))
        btn_close.bind("<Button-1>", lambda _e, o=outer: self._dismiss(o))

        outer.pack(fill=tk.X, pady=(6, 0))
        self._container.place(relx=1.0, rely=1.0, x=-18, y=-46, anchor="se")
        self._container.lift()

        after_id = None
        if level != "error":
            after_id = self.root.after(T.TOAST_DURATION_MS, lambda o=outer: self._dismiss(o))
        self._toasts.append((outer, after_id))

    def _dismiss(self, outer: tk.Frame):
        for idx, (frame, after_id) in enumerate(list(self._toasts)):
            if frame is outer:
                if after_id is not None:
                    try:
                        self.root.after_cancel(after_id)
                    except Exception:
                        pass
                self._toasts.pop(idx)
                break
        try:
            outer.destroy()
        except Exception:
            pass
        if not self._toasts:
            self._container.place_forget()
