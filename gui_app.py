"""Desktop GUI for the Sketch Drawing Project (Preprocess -> Sketch -> Vectorize -> G-Code -> DexArm)."""

from __future__ import annotations

import math
import multiprocessing
import queue
import threading
import time
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from tkinter.scrolledtext import ScrolledText

from PIL import Image, ImageDraw, ImageOps, ImageTk

import Jog
import pipeline_worker
import Send_GCode
from app_paths import get_default_dataset_dir
import theme as T
from ui_widgets import (
    LabeledInput,
    RoundedButton,
    RoundedCard,
    RoundedSlider,
    SegmentedControl,
    SidebarNavItem,
    StatusChip,
    ToastManager,
    ToggleSwitch,
    Tooltip,
    draw_arm_logo,
    draw_rounded_rect,
    enable_high_dpi,
)

# Default geometry/draw parameters (matching GCode.py and Vectorize.py) so the GUI
# does not import OpenCV/NumPy/scikit-image/PyTorch/rembg on startup.
DEFAULT_CENTER_X = 0.0
DEFAULT_CENTER_Y = 300.0
DEFAULT_Z_DOWN = -76.5
DEFAULT_Z_UP = -71.5
MIN_DRAW_SIZE_MM = 80.0
MAX_DRAW_SIZE_MM = 140.0

STEP_DEFS = [
    ("preprocess", "1. Preprocessing"),
    ("sketch", "2. Portrait Sketch (U-2-Net)"),
    ("vectorize", "3. Vectorize (Strokes)"),
    ("gcode", "4. G-Code Generation"),
    ("send", "5. Send to Rotrics DexArm"),
]

IMAGE_SLOTS = [
    ("input", "1. Input Image"),
    ("aligned", "2. Face Aligned"),
    ("nobg", "3. Background Removed"),
    ("mask", "4. Face Mask"),
    ("sketch", "5. Portrait Sketch"),
    ("binary", "6. Binary Lines"),
    ("skeleton", "7. Skeleton"),
    ("strokes", "8. Vector Strokes"),
    ("gcode", "9. G-Code Toolpath"),
]

SCREEN_META = {
    "image": ("Image & Caption", "Select a human face portrait (>128 px) and enter the name written below it."),
    "arm": ("Arm & Touch Height", "Connect to Rotrics DexArm, jog Z to touch the paper, and verify coordinates."),
    "size": ("Size & Style", "Choose the physical drawing size (80–140 mm) and review layout options."),
    "generate": ("Generate Sketch & G-Code", "Run Steps 1–4 to preprocess, sketch, vectorize, and build G-code."),
    "draw": ("Draw on DexArm", "Send the generated G-code to Rotrics DexArm or run the full pipeline."),
    "settings": ("Settings", "Switch between dark and light themes and configure workspace defaults."),
    "log_help": ("Log & Help", "View live console output, step timings, and the quick workflow guide."),
}

NAV_ITEMS = [
    ("image", "🖼", "Image", "1"),
    ("arm", "⌖", "Arm & Touch Height", "2"),
    ("size", "📐", "Size & Style", "3"),
    ("generate", "⚙", "Generate", "4"),
    ("draw", "▶", "Draw", "5"),
]

NAV_FOOTER_ITEMS = [
    ("settings", "◐", "Settings", ""),
    ("log_help", "☰", "Log & Help", ""),
]

SCREEN_ORDER = ["image", "arm", "size", "generate", "draw", "settings", "log_help"]


def _rounded_thumb_photo(pil_img: Image.Image, size: tuple[int, int], radius: int = 8) -> ImageTk.PhotoImage:
    """Create a rounded-corner PhotoImage thumbnail cleanly."""
    im = pil_img.copy()
    im.thumbnail(size, Image.Resampling.LANCZOS)
    im = im.convert("RGBA")
    mask = Image.new("L", im.size, 0)
    draw = ImageDraw.Draw(mask)
    draw.rounded_rectangle((0, 0, im.size[0] - 1, im.size[1] - 1), radius=radius, fill=255)
    im.putalpha(mask)
    return ImageTk.PhotoImage(im)


class SketchDrawingGUI:
    def __init__(
        self,
        root: tk.Tk,
        preload_models: bool = True,
        check_dexarm_on_start: bool = True,
        initial_theme: str = "dark",
    ):
        self.root = root
        self.pal: T.ThemePalette = T.THEMES.get(initial_theme, T.DARK_THEME)
        self.font_family = T.resolve_font_family(root)
        self.fonts = T.get_fonts(self.font_family)

        self.root.title("Rotrics DexArm Portrait Sketch Studio")
        self.root.geometry(T.WINDOW_DEFAULT_GEOMETRY)
        self.root.minsize(T.WINDOW_MIN_WIDTH, T.WINDOW_MIN_HEIGHT)
        self.root.configure(bg=self.pal.app_bg)

        self.dataset_dir = get_default_dataset_dir()
        self.preload_models = preload_models
        self.ui_queue: queue.Queue = queue.Queue()
        self.stop_event = threading.Event()
        self.worker_thread: threading.Thread | None = None
        self.worker_ctx = multiprocessing.get_context("spawn")
        self.worker_cmd_q = None
        self.worker_evt_q = None
        self.worker_proc = None
        self.current_run_id = 0
        self.pending_run_meta: dict | None = None
        self.is_busy = False
        self.dexarm_connected = not check_dexarm_on_start
        self.jog_dialog: JogZAxisDialog | None = None
        self.startup_dialog: DexArmStartupDialog | None = None
        self._poll_after_id: str | None = None
        self._resize_after_id: str | None = None
        self._last_viewer_size: tuple[int, int] = (0, 0)
        self._image_cache: dict[tuple[str, int], tuple[int, int, Image.Image]] = {}
        self._destroyed = False

        # Navigation & Visual State
        self.active_screen = "image"
        self.sidebar_collapsed = False
        self.log_drawer_open = False
        self.dark_mode_var = tk.BooleanVar(value=(self.pal.name == "dark"))
        self.image_valid = False
        self.z_calibrated = False

        # Core State variables (no default image on startup; user must choose one)
        self.image_path_var = tk.StringVar(value="")
        self.image_info_var = tk.StringVar(value="No image selected — please browse or enter an image file.")
        self.person_name_var = tk.StringVar(value="")
        self.draw_size_var = tk.DoubleVar(value=140.0)
        self.draw_size_text_var = tk.StringVar(value="140")
        self.port_var = tk.StringVar(value="COM10")
        self.port_status_var = tk.StringVar(value="Checking serial ports...")
        self.dexarm_conn_var = tk.StringVar(
            value="Checking..." if check_dexarm_on_start else "Ready"
        )
        self.z_down_var = tk.DoubleVar(value=DEFAULT_Z_DOWN)
        self.z_up_var = tk.DoubleVar(value=DEFAULT_Z_UP)
        self.center_x_var = tk.DoubleVar(value=DEFAULT_CENTER_X)
        self.center_y_var = tk.DoubleVar(value=DEFAULT_CENTER_Y)
        self.z_down_str_var = tk.StringVar(value=f"{DEFAULT_Z_DOWN:g}")
        self.z_up_str_var = tk.StringVar(value=f"{DEFAULT_Z_UP:g}")
        self.center_x_str_var = tk.StringVar(value=f"{DEFAULT_CENTER_X:g}")
        self.center_y_str_var = tk.StringVar(value=f"{DEFAULT_CENTER_Y:g}")
        self.dry_run_var = tk.BooleanVar(value=False)
        self.status_banner_var = tk.StringVar(
            value="Checking DexArm..." if check_dexarm_on_start else "Ready"
        )
        self.total_time_var = tk.StringVar(value="Total: --")
        self.active_image_title_var = tk.StringVar(value="Preview: Select or run pipeline")
        self.view_mode_var = tk.StringVar(value="focused")  # 'focused' or 'grid'
        self.screen_title_var = tk.StringVar(value=SCREEN_META["image"][0])
        self.screen_sub_var = tk.StringVar(value=SCREEN_META["image"][1])
        self.draw_summary_var = tk.StringVar(value="")

        self.step_status_vars: dict[str, tk.StringVar] = {}
        self.step_time_vars: dict[str, tk.StringVar] = {}
        self.step_timings: dict[str, float] = {}
        self.active_step_key: str | None = None
        self.active_step_start: float | None = None
        for key, _ in STEP_DEFS:
            self.step_status_vars[key] = tk.StringVar(value="Pending")
            self.step_time_vars[key] = tk.StringVar(value="--")

        self.generated_images: dict[str, Path] = {}
        self.thumb_refs: dict[str, ImageTk.PhotoImage] = {}
        self.thumb_cards: dict[str, tk.Canvas] = {}
        self.grid_refs: list[ImageTk.PhotoImage] = []
        self.main_preview_ref: ImageTk.PhotoImage | None = None
        self.selected_slot: str = "input"

        # Theme-tracked widget registries
        self._cards: list[tuple[RoundedCard, str]] = []
        self._buttons: list[tuple[RoundedButton, str]] = []
        self._inputs: list[tuple[LabeledInput, str]] = []
        self._nav_items: dict[str, SidebarNavItem] = {}
        self._screens: dict[str, tk.Frame] = {}
        self._plain_labels: list[tuple[tk.Label, str, str, str]] = []

        self.toast = ToastManager(self.root, lambda: self.pal, lambda: self.fonts)

        self._bind_var_sync()
        self._configure_ttk_styles()
        self._build_layout()
        self._refresh_ports()
        self._update_action_buttons()
        self._update_sidebar_states()
        self._update_draw_summary()
        self.show_screen("image")

        self.root.bind("<Destroy>", self._on_root_destroy)
        self._poll_after_id = self.root.after(80, self._poll_queue)
        self.root.after(20, lambda: self._validate_selected_image(show_popup=False))

        if check_dexarm_on_start:
            self.root.after(40, self._start_dexarm_check_dialog)
        elif preload_models:
            self._ensure_worker_process(preload=True)

    # ---------- Variable Sync & Validation ----------
    def _bind_var_sync(self):
        self._syncing = False

        def on_size_double(*_a):
            if self._syncing:
                return
            self._syncing = True
            try:
                val = float(self.draw_size_var.get())
                self.draw_size_text_var.set(f"{val:.0f}")
                if hasattr(self, "size_input"):
                    self.size_input.set_error("")
            except Exception:
                pass
            finally:
                self._syncing = False
            self._update_draw_summary()

        def on_size_text(*_a):
            if self._syncing:
                return
            raw = self.draw_size_text_var.get().strip()
            if not raw:
                if hasattr(self, "size_input"):
                    self.size_input.set_error("Enter a value between 80 and 140 mm")
                return
            try:
                val = float(raw)
            except ValueError:
                if hasattr(self, "size_input"):
                    self.size_input.set_error("Must be a number (80–140 mm)")
                return
            if val < MIN_DRAW_SIZE_MM or val > MAX_DRAW_SIZE_MM:
                if hasattr(self, "size_input"):
                    self.size_input.set_error("Range is 80 to 140 mm")
                return
            self._syncing = True
            try:
                self.draw_size_var.set(round(val, 1))
                if hasattr(self, "size_input"):
                    self.size_input.set_error("")
            finally:
                self._syncing = False
            self._update_draw_summary()

        self.draw_size_var.trace_add("write", on_size_double)
        self.draw_size_text_var.trace_add("write", on_size_text)

        def bind_coord(dvar: tk.DoubleVar, svar: tk.StringVar, inp_attr: str):
            def on_d(*_a):
                if self._syncing:
                    return
                self._syncing = True
                try:
                    svar.set(f"{float(dvar.get()):g}")
                    w = getattr(self, inp_attr, None)
                    if w is not None:
                        w.set_error("")
                except Exception:
                    pass
                finally:
                    self._syncing = False
                self._update_draw_summary()

            def on_s(*_a):
                if self._syncing:
                    return
                raw = svar.get().strip()
                w = getattr(self, inp_attr, None)
                try:
                    val = float(raw)
                    if not math.isfinite(val):
                        raise ValueError
                except ValueError:
                    if w is not None:
                        w.set_error("Enter a valid number")
                    return
                self._syncing = True
                try:
                    dvar.set(val)
                    if w is not None:
                        w.set_error("")
                finally:
                    self._syncing = False
                self._update_draw_summary()

            dvar.trace_add("write", on_d)
            svar.trace_add("write", on_s)

        bind_coord(self.z_down_var, self.z_down_str_var, "inp_z_down")
        bind_coord(self.z_up_var, self.z_up_str_var, "inp_z_up")
        bind_coord(self.center_x_var, self.center_x_str_var, "inp_center_x")
        bind_coord(self.center_y_var, self.center_y_str_var, "inp_center_y")
        self.port_var.trace_add("write", lambda *_a: self._update_draw_summary())
        self.dry_run_var.trace_add("write", lambda *_a: self._update_draw_summary())
        self.person_name_var.trace_add("write", lambda *_a: self._update_draw_summary())

        def on_image_path_change(*_a):
            if hasattr(self, "inp_image_path") and hasattr(self, "viewer_frame"):
                self._validate_selected_image(show_popup=False)

        self.image_path_var.trace_add("write", on_image_path_change)

    # ---------- Theme & Styling ----------
    def _configure_ttk_styles(self):
        p = self.pal
        style = ttk.Style()
        try:
            style.theme_use("clam")
        except Exception:
            pass
        style.configure(
            "Studio.Horizontal.TProgressbar",
            troughcolor=p.input_bg,
            background=p.accent,
            bordercolor=p.border,
            lightcolor=p.accent,
            darkcolor=p.accent,
            thickness=8,
        )
        style.configure(
            "Studio.Vertical.TScrollbar",
            troughcolor=p.sidebar_bg,
            background=p.raised_bg,
            bordercolor=p.border,
            arrowcolor=p.text_secondary,
        )
        style.configure(
            "Studio.Horizontal.TScrollbar",
            troughcolor=p.card_bg,
            background=p.raised_bg,
            bordercolor=p.border,
            arrowcolor=p.text_secondary,
        )

    def toggle_theme(self):
        next_name = "light" if self.pal.name == "dark" else "dark"
        self.set_theme(next_name)

    def set_theme(self, theme_name: str):
        self.pal = T.THEMES.get(theme_name, T.DARK_THEME)
        self.dark_mode_var.set(self.pal.name == "dark")
        p = self.pal
        self._configure_ttk_styles()
        self.root.configure(bg=p.app_bg)
        self.main_shell.configure(bg=p.app_bg)
        self.sidebar_frame.configure(bg=p.sidebar_bg)
        self.sidebar_border.configure(bg=p.border)
        self.brand_frame.configure(bg=p.sidebar_bg)
        self.brand_text_frame.configure(bg=p.sidebar_bg)
        self.brand_title_lbl.configure(bg=p.sidebar_bg, fg=p.text_primary)
        self.brand_sub_lbl.configure(bg=p.sidebar_bg, fg=p.text_secondary)
        draw_arm_logo(self.logo_canvas, 36, p)
        self.logo_canvas.configure(bg=p.sidebar_bg)
        self.nav_list_frame.configure(bg=p.sidebar_bg)
        self.nav_divider.configure(bg=p.border)
        self.sidebar_conn_wrap.configure(bg=p.sidebar_bg)
        self.sidebar_conn_card.configure(bg=p.card_bg, highlightbackground=p.border)
        self.conn_dot_canvas.configure(bg=p.card_bg)
        self.conn_info_frame.configure(bg=p.card_bg)
        self.conn_title_lbl.configure(bg=p.card_bg, fg=p.text_primary)
        self.conn_port_lbl.configure(bg=p.card_bg, fg=p.text_secondary)
        self._redraw_conn_dot()

        self.content_area.configure(bg=p.app_bg)
        self.header_frame.configure(bg=p.app_bg)
        self.header_titles.configure(bg=p.app_bg)
        self.header_right.configure(bg=p.app_bg)
        self.header_title_lbl.configure(bg=p.app_bg, fg=p.text_primary)
        self.header_sub_lbl.configure(bg=p.app_bg, fg=p.text_secondary)
        self.body_panes.configure(bg=p.app_bg)
        self.left_col.configure(bg=p.app_bg)
        self.screen_host.configure(bg=p.app_bg)
        self.footer_nav.configure(bg=p.app_bg)
        self.right_col.configure(bg=p.app_bg)

        for scr in self._screens.values():
            scr.configure(bg=p.app_bg)

        for card, role in self._cards:
            bg = p.app_bg if role == "app" else p.card_bg
            card.apply_theme(p, parent_bg=bg, fonts=self.fonts)

        for btn, bg_role in self._buttons:
            bg = getattr(p, bg_role, p.card_bg)
            btn.apply_theme(p, parent_bg=bg, fonts=self.fonts)

        for inp, bg_role in self._inputs:
            bg = getattr(p, bg_role, p.card_bg)
            inp.apply_theme(p, parent_bg=bg, fonts=self.fonts)

        for item in self._nav_items.values():
            item.apply_theme(p, fonts=self.fonts)

        for lbl, bg_role, fg_role, font_key in self._plain_labels:
            try:
                lbl.configure(bg=getattr(p, bg_role), fg=getattr(p, fg_role), font=self.fonts[font_key])
            except Exception:
                pass

        for fr, bg_role in self._themed_frames:
            try:
                fr.configure(bg=getattr(p, bg_role))
            except Exception:
                pass

        self.status_chip.apply_theme(p, parent_bg=p.app_bg, fonts=self.fonts)
        self.theme_toggle_btn.configure(icon="☀" if p.name == "dark" else "☾")
        self.size_slider.apply_theme(p, parent_bg=p.card_bg, fonts=self.fonts)
        self.dry_switch.apply_theme(p, parent_bg=p.card_bg, fonts=self.fonts)
        self.theme_switch.apply_theme(p, parent_bg=p.card_bg, fonts=self.fonts)
        self.view_segmented.apply_theme(p, parent_bg=p.card_bg, fonts=self.fonts)

        self.preview_hdr.configure(bg=p.card_bg)
        self.preview_title_lbl.configure(bg=p.card_bg, fg=p.text_primary)
        self.viewer_frame.configure(bg=p.canvas_bg)
        self.gal_canvas.configure(bg=p.card_bg)
        self.gal_inner.configure(bg=p.card_bg)

        self.log_drawer_outer.configure(bg=p.border)
        self.log_drawer.configure(bg=p.card_bg)
        self.log_drawer_hdr.configure(bg=p.card_bg)
        self.log_drawer_title.configure(bg=p.card_bg, fg=p.text_secondary)
        self.log_text.configure(bg=p.input_bg, fg=p.text_primary, insertbackground=p.text_primary)

        self.status_bar.configure(bg=p.sidebar_bg)
        self.status_bar_border.configure(bg=p.border)
        self.status_msg_lbl.configure(bg=p.sidebar_bg, fg=p.text_secondary)
        self.status_chip_bar.apply_theme(p, parent_bg=p.sidebar_bg, fonts=self.fonts)

        self._style_port_radios()
        if hasattr(self, "img_info_lbl"):
            if self.image_valid:
                img_fg = p.success_text
            elif self.image_info_var.get().startswith(("File not found", "Invalid")):
                img_fg = p.danger
            else:
                img_fg = p.text_secondary
            self.img_info_lbl.configure(bg=p.card_bg, fg=img_fg)
        self._redraw_all_thumb_cards()
        self._render_viewer()

    # ---------- Layout Construction ----------
    def _track_frame(self, fr: tk.Frame, bg_role: str) -> tk.Frame:
        self._themed_frames.append((fr, bg_role))
        return fr

    def _track_label(self, lbl: tk.Label, bg_role: str, fg_role: str, font_key: str) -> tk.Label:
        self._plain_labels.append((lbl, bg_role, fg_role, font_key))
        return lbl

    def _make_card(
        self,
        parent: tk.Widget,
        title: str = "",
        parent_role: str = "app",
        auto_height: bool = True,
    ) -> RoundedCard:
        bg = self.pal.app_bg if parent_role == "app" else self.pal.card_bg
        c = RoundedCard(
            parent,
            title=title,
            pal=self.pal,
            parent_bg=bg,
            fonts=self.fonts,
            auto_height=auto_height,
        )
        self._cards.append((c, parent_role))
        return c

    def _make_btn(
        self,
        parent: tk.Widget,
        text: str = "",
        command=None,
        variant: str = "primary",
        icon: str = "",
        height: int = T.BUTTON_HEIGHT,
        width: int | None = None,
        bg_role: str = "card_bg",
        state: str = tk.NORMAL,
        tooltip: str | None = None,
    ) -> RoundedButton:
        b = RoundedButton(
            parent,
            text=text,
            command=command,
            variant=variant,
            icon=icon,
            height=height,
            width=width,
            fonts=self.fonts,
            pal=self.pal,
            parent_bg=getattr(self.pal, bg_role),
            state=state,
            tooltip=tooltip,
        )
        self._buttons.append((b, bg_role))
        return b

    def _make_input(
        self,
        parent: tk.Widget,
        label: str,
        var: tk.Variable,
        unit: str = "",
        mono: bool = False,
        tooltip: str = "",
        bg_role: str = "card_bg",
    ) -> LabeledInput:
        inp = LabeledInput(
            parent,
            label=label,
            variable=var,
            unit=unit,
            pal=self.pal,
            parent_bg=getattr(self.pal, bg_role),
            fonts=self.fonts,
            mono=mono,
            tooltip=tooltip,
        )
        self._inputs.append((inp, bg_role))
        return inp

    def _build_layout(self):
        self._themed_frames: list[tuple[tk.Frame, str]] = []
        p = self.pal

        # Top-level container above status bar & log drawer
        self.main_shell = tk.Frame(self.root, bg=p.app_bg)
        self.main_shell.pack(fill=tk.BOTH, expand=True)

        self._build_sidebar(self.main_shell)

        self.sidebar_border = tk.Frame(self.main_shell, bg=p.border, width=1)
        self.sidebar_border.pack(side=tk.LEFT, fill=tk.Y)

        self.content_area = tk.Frame(self.main_shell, bg=p.app_bg, padx=20, pady=16)
        self.content_area.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        self._build_main_header()
        self._build_main_body()
        self._build_log_drawer()
        self._build_status_bar()

    def _build_sidebar(self, parent: tk.Frame):
        p = self.pal
        self.sidebar_frame = tk.Frame(parent, bg=p.sidebar_bg, width=T.SIDEBAR_WIDTH)
        self.sidebar_frame.pack(side=tk.LEFT, fill=tk.Y)
        self.sidebar_frame.pack_propagate(False)

        # Brand + Collapse toggle
        self.brand_frame = tk.Frame(self.sidebar_frame, bg=p.sidebar_bg, padx=10, pady=14)
        self.brand_frame.pack(fill=tk.X)

        self.btn_collapse = self._make_btn(
            self.brand_frame,
            icon="«",
            variant="icon",
            command=self.toggle_sidebar,
            bg_role="sidebar_bg",
            tooltip="Collapse / expand navigation sidebar",
        )
        self.btn_collapse.pack(side=tk.RIGHT, padx=(4, 0))

        self.logo_canvas = tk.Canvas(self.brand_frame, width=36, height=36, bg=p.sidebar_bg, bd=0, highlightthickness=0)
        self.logo_canvas.pack(side=tk.LEFT)
        draw_arm_logo(self.logo_canvas, 36, p)

        self.brand_text_frame = tk.Frame(self.brand_frame, bg=p.sidebar_bg)
        self.brand_text_frame.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(8, 0))
        self.brand_title_lbl = tk.Label(
            self.brand_text_frame,
            text="Rotrics DexArm",
            bg=p.sidebar_bg,
            fg=p.text_primary,
            font=self.fonts["sidebar_brand"],
            anchor="w",
        )
        self.brand_title_lbl.pack(fill=tk.X)
        self.brand_sub_lbl = tk.Label(
            self.brand_text_frame,
            text="Sketch Studio",
            bg=p.sidebar_bg,
            fg=p.text_secondary,
            font=self.fonts["sidebar_sub"],
            anchor="w",
        )
        self.brand_sub_lbl.pack(fill=tk.X)

        # Navigation items
        self.nav_list_frame = tk.Frame(self.sidebar_frame, bg=p.sidebar_bg, padx=8)
        self.nav_list_frame.pack(fill=tk.BOTH, expand=True, pady=(4, 8))

        for key, icon, label, num in NAV_ITEMS:
            item = SidebarNavItem(
                self.nav_list_frame,
                key=key,
                icon=icon,
                label=label,
                step_num=num,
                command=self._on_nav_click,
                pal=p,
                fonts=self.fonts,
            )
            item.pack(fill=tk.X, pady=(0, T.NAV_ITEM_GAP))
            self._nav_items[key] = item

        self.nav_divider = tk.Frame(self.nav_list_frame, bg=p.border, height=1)
        self.nav_divider.pack(fill=tk.X, pady=(6, 12), padx=6)

        for key, icon, label, num in NAV_FOOTER_ITEMS:
            item = SidebarNavItem(
                self.nav_list_frame,
                key=key,
                icon=icon,
                label=label,
                step_num=num,
                command=self._on_nav_click,
                pal=p,
                fonts=self.fonts,
            )
            item.pack(fill=tk.X, pady=(0, T.NAV_ITEM_GAP))
            self._nav_items[key] = item

        # Keyboard Up/Down navigation across sidebar items
        nav_keys = [k for k, *_ in NAV_ITEMS] + [k for k, *_ in NAV_FOOTER_ITEMS]
        for idx, k in enumerate(nav_keys):
            w = self._nav_items[k]
            prev_k = nav_keys[(idx - 1) % len(nav_keys)]
            next_k = nav_keys[(idx + 1) % len(nav_keys)]
            w.bind("<Up>", lambda _e, pk=prev_k: self._nav_items[pk].focus_set())
            w.bind("<Down>", lambda _e, nk=next_k: self._nav_items[nk].focus_set())

        # Bottom connection status card
        self.sidebar_conn_wrap = tk.Frame(self.sidebar_frame, bg=p.sidebar_bg, padx=10, pady=12)
        self.sidebar_conn_wrap.pack(fill=tk.X, side=tk.BOTTOM)

        self.sidebar_conn_card = tk.Frame(
            self.sidebar_conn_wrap,
            bg=p.card_bg,
            padx=10,
            pady=10,
            highlightthickness=1,
            highlightbackground=p.border,
        )
        self.sidebar_conn_card.pack(fill=tk.X)

        conn_top = self._track_frame(tk.Frame(self.sidebar_conn_card, bg=p.card_bg), "card_bg")
        conn_top.pack(fill=tk.X)

        self.conn_dot_canvas = tk.Canvas(conn_top, width=12, height=12, bg=p.card_bg, bd=0, highlightthickness=0)
        self.conn_dot_canvas.pack(side=tk.LEFT, pady=2)
        self._redraw_conn_dot()

        self.conn_info_frame = tk.Frame(conn_top, bg=p.card_bg)
        self.conn_info_frame.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(8, 0))
        self.conn_title_lbl = tk.Label(
            self.conn_info_frame,
            textvariable=self.dexarm_conn_var,
            bg=p.card_bg,
            fg=p.text_primary,
            font=self.fonts["caption_bold"],
            anchor="w",
        )
        self.conn_title_lbl.pack(fill=tk.X)
        self.conn_port_lbl = tk.Label(
            self.conn_info_frame,
            textvariable=self.port_var,
            bg=p.card_bg,
            fg=p.text_secondary,
            font=self.fonts["mono_sm"],
            anchor="w",
        )
        self.conn_port_lbl.pack(fill=tk.X)

        self.btn_sidebar_conn = self._make_btn(
            self.sidebar_conn_card,
            text="Connect",
            command=self._recheck_dexarm_from_panel,
            variant="secondary",
            height=32,
            bg_role="card_bg",
            tooltip="Scan USB serial ports and connect/verify DexArm",
        )
        self.btn_sidebar_conn.pack(fill=tk.X, pady=(8, 0))

    def _redraw_conn_dot(self):
        self.conn_dot_canvas.delete("all")
        col = self.pal.success_text if self.dexarm_connected else self.pal.danger
        self.conn_dot_canvas.create_oval(2, 2, 10, 10, fill=col, outline="")

    def toggle_sidebar(self):
        self.sidebar_collapsed = not self.sidebar_collapsed
        if self.sidebar_collapsed:
            self.sidebar_frame.configure(width=T.SIDEBAR_COLLAPSED_WIDTH)
            self.logo_canvas.pack_forget()
            self.brand_text_frame.pack_forget()
            self.btn_collapse.configure(icon="»")
            self.conn_info_frame.pack_forget()
            self.btn_sidebar_conn.configure(text="", icon="🔌", width=40)
            self.sidebar_conn_card.configure(padx=6, pady=8)
        else:
            self.sidebar_frame.configure(width=T.SIDEBAR_WIDTH)
            self.btn_collapse.pack_forget()
            self.btn_collapse.pack(side=tk.RIGHT, padx=(4, 0))
            self.btn_collapse.configure(icon="«")
            self.logo_canvas.pack(side=tk.LEFT)
            self.brand_text_frame.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(8, 0))
            self.conn_info_frame.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(8, 0))
            self.btn_sidebar_conn.configure(
                text="Re-check" if self.dexarm_connected else "Connect",
                icon="",
                width=200,
            )
            self.sidebar_conn_card.configure(padx=10, pady=10)

        for item in self._nav_items.values():
            item.set_collapsed(self.sidebar_collapsed)

    def _build_main_header(self):
        p = self.pal
        self.header_frame = tk.Frame(self.content_area, bg=p.app_bg)
        self.header_frame.pack(fill=tk.X, pady=(0, 12))

        self.header_titles = tk.Frame(self.header_frame, bg=p.app_bg)
        self.header_titles.pack(side=tk.LEFT, fill=tk.X, expand=True)

        self.header_title_lbl = tk.Label(
            self.header_titles,
            textvariable=self.screen_title_var,
            bg=p.app_bg,
            fg=p.text_primary,
            font=self.fonts["title"],
            anchor="w",
        )
        self.header_title_lbl.pack(fill=tk.X)
        self.header_sub_lbl = tk.Label(
            self.header_titles,
            textvariable=self.screen_sub_var,
            bg=p.app_bg,
            fg=p.text_secondary,
            font=self.fonts["subtitle"],
            anchor="w",
        )
        self.header_sub_lbl.pack(fill=tk.X, pady=(2, 0))

        self.header_right = tk.Frame(self.header_frame, bg=p.app_bg)
        self.header_right.pack(side=tk.RIGHT, anchor="ne")

        self.status_chip = StatusChip(
            self.header_right,
            text="Checking",
            tone="accent",
            pal=p,
            parent_bg=p.app_bg,
            fonts=self.fonts,
        )
        self.status_chip.pack(side=tk.LEFT, padx=(0, 8), pady=4)

        self.theme_toggle_btn = self._make_btn(
            self.header_right,
            icon="☀" if p.name == "dark" else "☾",
            variant="icon",
            command=self.toggle_theme,
            bg_role="app_bg",
            tooltip="Toggle Dark / Light theme",
        )
        self.theme_toggle_btn.pack(side=tk.LEFT)

    def _build_main_body(self):
        p = self.pal
        self.body_panes = tk.Frame(self.content_area, bg=p.app_bg)
        self.body_panes.pack(fill=tk.BOTH, expand=True)

        # Left column: Active screen + footer Next Step / Stop
        self.left_col = tk.Frame(self.body_panes, bg=p.app_bg, width=475)
        self.left_col.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 16))
        self.left_col.pack_propagate(False)

        self.screen_host = tk.Frame(self.left_col, bg=p.app_bg)
        self.screen_host.pack(fill=tk.BOTH, expand=True)

        self._build_all_screens()

        # Screen footer (Next step + always-visible STOP while drawing/running)
        self.footer_nav = tk.Frame(self.left_col, bg=p.app_bg)
        self.footer_nav.pack(fill=tk.X, side=tk.BOTTOM, pady=(12, 0))

        self.btn_stop = self._make_btn(
            self.footer_nav,
            text="STOP",
            icon="■",
            command=self._request_stop,
            variant="danger",
            bg_role="app_bg",
            state=tk.DISABLED,
            tooltip="Stop streaming / cancel active task and lift pen",
        )

        self.footer_next_row = self._track_frame(tk.Frame(self.footer_nav, bg=p.app_bg), "app_bg")
        self.footer_next_row.pack(fill=tk.X)

        self.btn_back_step = self._make_btn(
            self.footer_next_row,
            text="← Back",
            command=self._go_prev_step,
            variant="tertiary",
            width=90,
            bg_role="app_bg",
            tooltip="Return to previous step",
        )
        self.btn_back_step.pack(side=tk.LEFT)

        self.btn_next_step = self._make_btn(
            self.footer_next_row,
            text="Next step →",
            command=self._go_next_step,
            variant="primary",
            bg_role="app_bg",
            tooltip="Proceed to the next step in the workflow",
        )
        self.btn_next_step.pack(side=tk.RIGHT)

        # Right column: Preview card + Thumbnail strip
        self.right_col = tk.Frame(self.body_panes, bg=p.app_bg)
        self.right_col.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self._build_preview_panel(self.right_col)

    def _build_all_screens(self):
        p = self.pal
        for key in SCREEN_ORDER:
            fr = tk.Frame(self.screen_host, bg=p.app_bg)
            self._screens[key] = fr

        # ----- SCREEN 1: IMAGE -----
        s1 = self._screens["image"]
        c_img = self._make_card(s1, "Portrait Photo (> 128 px)")
        c_img.pack(fill=tk.X, pady=(0, T.CARD_GAP))

        self.inp_image_path = self._make_input(
            c_img.body,
            label="Image file path",
            var=self.image_path_var,
            tooltip="Select a portrait photo whose width and height are both > 128 px",
        )
        self.inp_image_path.pack(fill=tk.X)
        self.inp_image_path.entry.bind("<FocusOut>", lambda _e: self._validate_selected_image(show_popup=False))
        self.inp_image_path.entry.bind("<Return>", lambda _e: self._validate_selected_image(show_popup=True))

        img_btn_row = self._track_frame(tk.Frame(c_img.body, bg=p.card_bg), "card_bg")
        img_btn_row.pack(fill=tk.X, pady=(10, 8))
        self.btn_browse_img = self._make_btn(
            img_btn_row,
            text="Browse Image...",
            icon="📂",
            command=self._browse_image,
            variant="secondary",
            tooltip="Choose a human face photo from disk",
        )
        self.btn_browse_img.pack(side=tk.LEFT)

        self.img_info_lbl = tk.Label(
            c_img.body,
            textvariable=self.image_info_var,
            bg=p.card_bg,
            fg=p.text_secondary,
            anchor="w",
            justify=tk.LEFT,
            wraplength=390,
            font=self.fonts["caption"],
        )
        self.img_info_lbl.pack(fill=tk.X)

        c_cap = self._make_card(s1, "Caption & Watermark")
        c_cap.pack(fill=tk.X)
        self.inp_person_name = self._make_input(
            c_cap.body,
            label="Person Name (written below sketch)",
            var=self.person_name_var,
            tooltip="Optional name written at the left bottom just below the portrait",
        )
        self.inp_person_name.pack(fill=tk.X)
        cap_note = self._track_label(
            tk.Label(
                c_cap.body,
                text="Name sits at left bottom and 'Generated By: PIEAS CV LAB' at right bottom just below the sketch.",
                bg=p.card_bg,
                fg=p.text_secondary,
                font=self.fonts["caption"],
                wraplength=385,
                justify=tk.LEFT,
                anchor="w",
            ),
            "card_bg",
            "text_secondary",
            "caption",
        )
        cap_note.pack(fill=tk.X, pady=(8, 0))

        # ----- SCREEN 2: ARM & TOUCH HEIGHT -----
        s2 = self._screens["arm"]
        c_port = self._make_card(s2, "Serial Port & Connection")
        c_port.pack(fill=tk.X, pady=(0, T.CARD_GAP))

        port_row = self._track_frame(tk.Frame(c_port.body, bg=p.card_bg), "card_bg")
        port_row.pack(fill=tk.X)
        self._port_radios: list[tk.Radiobutton] = []
        for port_name in Send_GCode.AVAILABLE_PORTS:
            rb = tk.Radiobutton(
                port_row,
                text=port_name,
                value=port_name,
                variable=self.port_var,
                font=self.fonts["body_bold"],
                cursor="hand2",
                relief=tk.FLAT,
                bd=0,
            )
            rb.pack(side=tk.LEFT, padx=(0, 12))
            self._port_radios.append(rb)
        self._style_port_radios()

        self.btn_detect_dexarm = self._make_btn(
            port_row,
            text="Detect",
            command=self._recheck_dexarm_from_panel,
            variant="secondary",
            height=34,
            width=92,
            tooltip="Scan USB serial ports and probe DexArm",
        )
        self.btn_detect_dexarm.pack(side=tk.RIGHT, padx=(6, 0))

        self.btn_refresh_ports = self._make_btn(
            port_row,
            text="Refresh",
            command=self._refresh_ports,
            variant="tertiary",
            height=34,
            width=70,
            tooltip="Refresh list of available COM ports",
        )
        self.btn_refresh_ports.pack(side=tk.RIGHT)

        port_stat_lbl = self._track_label(
            tk.Label(
                c_port.body,
                textvariable=self.port_status_var,
                bg=p.card_bg,
                fg=p.text_secondary,
                font=self.fonts["caption"],
                anchor="w",
                wraplength=390,
                justify=tk.LEFT,
            ),
            "card_bg",
            "text_secondary",
            "caption",
        )
        port_stat_lbl.pack(fill=tk.X, pady=(6, 10))

        arm_btns = self._track_frame(tk.Frame(c_port.body, bg=p.card_bg), "card_bg")
        arm_btns.pack(fill=tk.X)
        self.btn_jog_z = self._make_btn(
            arm_btns,
            text="Jog Z (Touch)...",
            icon="⌖",
            command=self._open_jog_dialog,
            variant="secondary",
            tooltip="Move the arm down on Z until the pen touches the paper, then enter Z Down",
        )
        self.btn_jog_z.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 8))

        self.btn_home = self._make_btn(
            arm_btns,
            text="Home (M1112)",
            command=self._start_home,
            variant="secondary",
            tooltip="Send M888 P0 and M1112 to return DexArm to home position",
        )
        self.btn_home.pack(side=tk.RIGHT)

        c_cal = self._make_card(s2, "Z-Axis & Drawing Center")
        c_cal.pack(fill=tk.X)

        grid_cal = self._track_frame(tk.Frame(c_cal.body, bg=p.card_bg), "card_bg")
        grid_cal.pack(fill=tk.X)
        grid_cal.columnconfigure(0, weight=1)
        grid_cal.columnconfigure(1, weight=1)

        self.inp_z_down = self._make_input(
            grid_cal, "Z Down (touch)", self.z_down_str_var, unit="mm", mono=True,
            tooltip="Pen-down Z height where the tip touches paper",
        )
        self.inp_z_down.grid(row=0, column=0, sticky="ew", padx=(0, 8), pady=(0, 8))

        self.inp_z_up = self._make_input(
            grid_cal, "Z Up (travel)", self.z_up_str_var, unit="mm", mono=True,
            tooltip="Pen-up travel Z height clear of paper",
        )
        self.inp_z_up.grid(row=0, column=1, sticky="ew", pady=(0, 8))

        self.inp_center_x = self._make_input(
            grid_cal, "Center X", self.center_x_str_var, unit="mm", mono=True,
            tooltip="Machine X coordinate at the center of the drawing",
        )
        self.inp_center_x.grid(row=1, column=0, sticky="ew", padx=(0, 8))

        self.inp_center_y = self._make_input(
            grid_cal, "Center Y", self.center_y_str_var, unit="mm", mono=True,
            tooltip="Machine Y coordinate at the center of the drawing (Home = 300)",
        )
        self.inp_center_y.grid(row=1, column=1, sticky="ew")

        self.dry_switch = ToggleSwitch(
            c_cal.body,
            text="Dry Run (draw in air at Z Up)",
            variable=self.dry_run_var,
            pal=p,
            parent_bg=p.card_bg,
            fonts=self.fonts,
            tooltip="Test motion safely above the paper without lowering the pen to Z Down",
        )
        self.dry_switch.pack(fill=tk.X, pady=(12, 0))

        # ----- SCREEN 3: SIZE & STYLE -----
        s3 = self._screens["size"]
        c_sz = self._make_card(s3, "Sketch Physical Size (80–140 mm)")
        c_sz.pack(fill=tk.X, pady=(0, T.CARD_GAP))

        self.size_slider = RoundedSlider(
            c_sz.body,
            variable=self.draw_size_var,
            from_=MIN_DRAW_SIZE_MM,
            to=MAX_DRAW_SIZE_MM,
            unit="mm",
            pal=p,
            parent_bg=p.card_bg,
            fonts=self.fonts,
            tooltip="Drag to adjust longest side of the portrait sketch on paper",
        )
        self.size_slider.pack(fill=tk.X, pady=(0, 10))

        sz_row = self._track_frame(tk.Frame(c_sz.body, bg=p.card_bg), "card_bg")
        sz_row.pack(fill=tk.X)
        self.size_input = self._make_input(
            sz_row,
            label="Exact size",
            var=self.draw_size_text_var,
            unit="mm",
            mono=True,
            tooltip="Enter exact sketch size between 80 and 140 mm",
        )
        self.size_input.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 10))

        presets_col = self._track_frame(tk.Frame(sz_row, bg=p.card_bg), "card_bg")
        presets_col.pack(side=tk.RIGHT, anchor="s")
        self._track_label(
            tk.Label(presets_col, text="Quick presets", bg=p.card_bg, fg=p.text_secondary, font=self.fonts["caption_bold"], anchor="w"),
            "card_bg", "text_secondary", "caption_bold",
        ).pack(fill=tk.X, pady=(0, 4))
        p_btns = self._track_frame(tk.Frame(presets_col, bg=p.card_bg), "card_bg")
        p_btns.pack()
        for val in (80, 100, 120, 140):
            b = self._make_btn(
                p_btns,
                text=f"{val}",
                command=lambda v=val: self.draw_size_var.set(float(v)),
                variant="secondary",
                height=36,
                width=50,
                tooltip=f"Set sketch size to {val} mm",
            )
            b.pack(side=tk.LEFT, padx=(0, 4))

        c_style_info = self._make_card(s3, "Vectorization & Caption Layout")
        c_style_info.pack(fill=tk.X)
        style_txt = (
            "• High-res face crop (2.5× upscale) with sensitive eye/nose/mouth line extraction.\n"
            "• Automatic spur pruning, 0.8 mm deduplication, mm-space smoothing & resampling.\n"
            "• Person Name (left) and 'Generated By: PIEAS CV LAB' (right) placed below sketch."
        )
        self._track_label(
            tk.Label(
                c_style_info.body,
                text=style_txt,
                bg=p.card_bg,
                fg=p.text_secondary,
                font=self.fonts["caption"],
                justify=tk.LEFT,
                wraplength=390,
                anchor="w",
            ),
            "card_bg", "text_secondary", "caption",
        ).pack(fill=tk.X)

        # ----- SCREEN 4: GENERATE -----
        s4 = self._screens["generate"]
        c_gen = self._make_card(s4, "Generate Portrait Sketch & G-Code")
        c_gen.pack(fill=tk.X, pady=(0, T.CARD_GAP))

        self.btn_process_only = self._make_btn(
            c_gen.body,
            text="Generate Sketch & G-Code",
            icon="⚙",
            command=lambda: self._start_pipeline(send_to_arm=False),
            variant="primary",
            tooltip="Run Preprocessing, U-2-Net Sketch, Vectorizer, and G-Code generation (works offline)",
        )
        self.btn_process_only.pack(fill=tk.X)

        c_steps = self._make_card(s4, "Pipeline Step Timings")
        c_steps.pack(fill=tk.X)
        for key, label in STEP_DEFS:
            row = self._track_frame(tk.Frame(c_steps.body, bg=p.card_bg), "card_bg")
            row.pack(fill=tk.X, pady=3)
            self._track_label(
                tk.Label(row, text=label, bg=p.card_bg, fg=p.text_primary, font=self.fonts["caption_bold"], anchor="w"),
                "card_bg", "text_primary", "caption_bold",
            ).pack(side=tk.LEFT)
            self._track_label(
                tk.Label(row, textvariable=self.step_time_vars[key], bg=p.card_bg, fg=p.accent, font=self.fonts["mono_sm"], width=8, anchor="e"),
                "card_bg", "accent", "mono_sm",
            ).pack(side=tk.RIGHT)
            self._track_label(
                tk.Label(row, textvariable=self.step_status_vars[key], bg=p.card_bg, fg=p.text_secondary, font=self.fonts["caption"], width=12, anchor="e"),
                "card_bg", "text_secondary", "caption",
            ).pack(side=tk.RIGHT, padx=(0, 6))

        tot_sep = self._track_frame(tk.Frame(c_steps.body, bg=p.border, height=1), "border")
        tot_sep.pack(fill=tk.X, pady=(8, 8))
        tot_row = self._track_frame(tk.Frame(c_steps.body, bg=p.card_bg), "card_bg")
        tot_row.pack(fill=tk.X)
        self._track_label(
            tk.Label(tot_row, text="Total Pipeline Time", bg=p.card_bg, fg=p.text_primary, font=self.fonts["body_bold"]),
            "card_bg", "text_primary", "body_bold",
        ).pack(side=tk.LEFT)
        self._track_label(
            tk.Label(tot_row, textvariable=self.total_time_var, bg=p.card_bg, fg=p.success_text, font=self.fonts["mono"]),
            "card_bg", "success_text", "mono",
        ).pack(side=tk.RIGHT)

        # ----- SCREEN 5: DRAW -----
        s5 = self._screens["draw"]
        c_draw = self._make_card(s5, "Send & Draw on Rotrics DexArm")
        c_draw.pack(fill=tk.X, pady=(0, T.CARD_GAP))

        self.btn_send_only = self._make_btn(
            c_draw.body,
            text="Send & Draw G-Code (Step 5)",
            icon="▶",
            command=self._start_send_only,
            variant="success",
            tooltip="Stream Dataset/sketch.gcode directly to the connected DexArm",
        )
        self.btn_send_only.pack(fill=tk.X, pady=(0, 8))

        self.btn_run_all = self._make_btn(
            c_draw.body,
            text="Run Full Pipeline & Send",
            icon="⚡",
            command=lambda: self._start_pipeline(send_to_arm=True),
            variant="primary",
            tooltip="Run Steps 1–4 and immediately stream the G-code to DexArm",
        )
        self.btn_run_all.pack(fill=tk.X, pady=(0, 8))

        self.btn_draw_home = self._make_btn(
            c_draw.body,
            text="Home DexArm (M1112)",
            command=self._start_home,
            variant="secondary",
            tooltip="Home the robotic arm before or after drawing",
        )
        self.btn_draw_home.pack(fill=tk.X)

        c_sum = self._make_card(s5, "Active Machine Configuration")
        c_sum.pack(fill=tk.X)
        self._track_label(
            tk.Label(
                c_sum.body,
                textvariable=self.draw_summary_var,
                bg=p.card_bg,
                fg=p.text_primary,
                font=self.fonts["mono_sm"],
                justify=tk.LEFT,
                anchor="w",
            ),
            "card_bg", "text_primary", "mono_sm",
        ).pack(fill=tk.X)

        # ----- SCREEN 6: SETTINGS -----
        s6 = self._screens["settings"]
        c_app = self._make_card(s6, "Appearance")
        c_app.pack(fill=tk.X, pady=(0, T.CARD_GAP))
        self.theme_switch = ToggleSwitch(
            c_app.body,
            text="Dark Theme (recommended)",
            variable=self.dark_mode_var,
            command=lambda: self.set_theme("dark" if self.dark_mode_var.get() else "light"),
            pal=p,
            parent_bg=p.card_bg,
            fonts=self.fonts,
            tooltip="Switch between Dark and Light colour themes",
        )
        self.theme_switch.pack(fill=tk.X)

        c_def = self._make_card(s6, "Workspace & Calibration Defaults")
        c_def.pack(fill=tk.X)
        self._track_label(
            tk.Label(
                c_def.body,
                text=f"Dataset output folder:\n{self.dataset_dir}",
                bg=p.card_bg,
                fg=p.text_secondary,
                font=self.fonts["mono_sm"],
                justify=tk.LEFT,
                wraplength=390,
                anchor="w",
            ),
            "card_bg", "text_secondary", "mono_sm",
        ).pack(fill=tk.X, pady=(0, 10))
        self._make_btn(
            c_def.body,
            text="Reset Z & Center Defaults",
            command=self._reset_calibration_defaults,
            variant="secondary",
            tooltip="Restore Z Down=-76.5, Z Up=-71.5, Center=(0, 300)",
        ).pack(fill=tk.X)

        # ----- SCREEN 7: LOG & HELP -----
        s7 = self._screens["log_help"]
        c_help = self._make_card(s7, "Quick Workflow Guide & Console Log")
        c_help.pack(fill=tk.X)
        guide = (
            "1. Image: Pick a portrait (>128 px) and optional caption name.\n"
            "2. Arm & Touch Height: Connect DexArm and jog Z to paper.\n"
            "3. Size & Style: Choose physical sketch size (80–140 mm).\n"
            "4. Generate: Build sketch, vector strokes, and G-code.\n"
            "5. Draw: Stream to DexArm (STOP halts & homes anytime)."
        )
        self._track_label(
            tk.Label(
                c_help.body,
                text=guide,
                bg=p.card_bg,
                fg=p.text_secondary,
                font=self.fonts["caption"],
                justify=tk.LEFT,
                wraplength=430,
                anchor="w",
            ),
            "card_bg", "text_secondary", "caption",
        ).pack(fill=tk.X, pady=(0, 12))
        self._make_btn(
            c_help.body,
            text="Open / Close Log Drawer",
            icon="☰",
            command=self.toggle_log_drawer,
            variant="secondary",
            tooltip="Expand or collapse the monospace log drawer at the bottom of the window",
        ).pack(fill=tk.X)

    def _style_port_radios(self):
        p = self.pal
        for rb in getattr(self, "_port_radios", []):
            rb.configure(
                bg=p.card_bg,
                fg=p.text_primary,
                selectcolor=p.input_bg,
                activebackground=p.card_bg,
                activeforeground=p.accent,
                highlightthickness=0,
            )

    def _build_preview_panel(self, parent: tk.Frame):
        p = self.pal
        self.preview_card = self._make_card(parent, parent_role="app", auto_height=False)
        self.preview_card.pack(fill=tk.BOTH, expand=True)

        # Top bar with title + segmented control
        self.preview_hdr = tk.Frame(self.preview_card.body, bg=p.card_bg)
        self.preview_hdr.pack(fill=tk.X, pady=(0, 8))

        self.view_segmented = SegmentedControl(
            self.preview_hdr,
            options=[("focused", "Focused"), ("grid", "All 9 Grid")],
            variable=self.view_mode_var,
            command=self._render_viewer,
            pal=p,
            parent_bg=p.card_bg,
            fonts=self.fonts,
        )
        self.view_segmented.pack(side=tk.RIGHT, padx=(8, 0))

        self.preview_title_lbl = tk.Label(
            self.preview_hdr,
            textvariable=self.active_image_title_var,
            bg=p.card_bg,
            fg=p.text_primary,
            font=self.fonts["caption_bold"],
            anchor="w",
        )
        self.preview_title_lbl.pack(side=tk.LEFT, fill=tk.X, expand=True)

        # Viewer container
        self.viewer_frame = tk.Frame(self.preview_card.body, bg=p.canvas_bg, padx=8, pady=8)
        self.viewer_frame.pack(fill=tk.BOTH, expand=True)
        self.viewer_frame.bind("<Configure>", self._on_viewer_configure)

        # Rounded thumbnail strip underneath
        strip_wrap = self._track_frame(tk.Frame(self.preview_card.body, bg=p.card_bg), "card_bg")
        strip_wrap.pack(fill=tk.X, pady=(10, 0))

        self.gal_canvas = tk.Canvas(strip_wrap, bg=p.card_bg, height=96, highlightthickness=0, bd=0)
        gal_scroll = ttk.Scrollbar(
            strip_wrap,
            orient=tk.HORIZONTAL,
            command=self.gal_canvas.xview,
            style="Studio.Horizontal.TScrollbar",
        )
        self.gal_inner = tk.Frame(self.gal_canvas, bg=p.card_bg, pady=4)
        self.gal_inner.bind("<Configure>", lambda _e: self.gal_canvas.configure(scrollregion=self.gal_canvas.bbox("all")))
        self.gal_canvas.create_window((0, 0), window=self.gal_inner, anchor="nw")
        self.gal_canvas.configure(xscrollcommand=gal_scroll.set)
        self.gal_canvas.pack(fill=tk.X)
        gal_scroll.pack(fill=tk.X, pady=(2, 0))

        for key, title in IMAGE_SLOTS:
            tc = tk.Canvas(
                self.gal_inner,
                width=T.THUMB_WIDTH + 16,
                height=T.THUMB_HEIGHT + 22,
                bg=p.card_bg,
                bd=0,
                highlightthickness=0,
                cursor="hand2",
            )
            tc.pack(side=tk.LEFT, padx=(0, 8))
            tc.bind("<Button-1>", lambda _e, k=key: self._select_image_slot(k))
            Tooltip(tc, f"Inspect {title}", lambda: self.pal)
            self.thumb_cards[key] = tc
        self._redraw_all_thumb_cards()

    def _build_log_drawer(self):
        p = self.pal
        self.log_drawer_outer = tk.Frame(self.root, bg=p.border, pady=1)
        self.log_drawer = tk.Frame(self.log_drawer_outer, bg=p.card_bg, padx=16, pady=8)
        self.log_drawer.pack(fill=tk.BOTH, expand=True)

        self.log_drawer_hdr = tk.Frame(self.log_drawer, bg=p.card_bg)
        self.log_drawer_hdr.pack(fill=tk.X, pady=(0, 4))
        self.log_drawer_title = tk.Label(
            self.log_drawer_hdr,
            text="OUTPUT CONSOLE & TIMING LOG",
            bg=p.card_bg,
            fg=p.text_secondary,
            font=self.fonts["caption_bold"],
            anchor="w",
        )
        self.log_drawer_title.pack(side=tk.LEFT)
        self._make_btn(
            self.log_drawer_hdr,
            text="Hide ▾",
            command=self.toggle_log_drawer,
            variant="tertiary",
            height=24,
            width=64,
            bg_role="card_bg",
        ).pack(side=tk.RIGHT)

        self.log_text = ScrolledText(
            self.log_drawer,
            height=7,
            bg=p.input_bg,
            fg=p.text_primary,
            insertbackground=p.text_primary,
            relief=tk.FLAT,
            font=self.fonts["mono_sm"],
            state=tk.DISABLED,
        )
        self.log_text.pack(fill=tk.X)

    def _build_status_bar(self):
        p = self.pal
        self.status_bar_border = tk.Frame(self.root, bg=p.border, height=1)
        self.status_bar_border.pack(fill=tk.X, side=tk.BOTTOM)

        self.status_bar = tk.Frame(self.root, bg=p.sidebar_bg, height=T.STATUS_BAR_HEIGHT, padx=16)
        self.status_bar.pack(fill=tk.X, side=tk.BOTTOM)
        self.status_bar.pack_propagate(False)

        self.status_chip_bar = StatusChip(
            self.status_bar,
            text="Ready",
            tone="neutral",
            pal=p,
            parent_bg=p.sidebar_bg,
            fonts=self.fonts,
        )
        self.status_chip_bar.pack(side=tk.LEFT, pady=3)

        self.status_msg_lbl = tk.Label(
            self.status_bar,
            textvariable=self.status_banner_var,
            bg=p.sidebar_bg,
            fg=p.text_secondary,
            font=self.fonts["caption"],
            anchor="w",
        )
        self.status_msg_lbl.pack(side=tk.LEFT, padx=(10, 12), fill=tk.X, expand=True)

        self.btn_log_toggle = self._make_btn(
            self.status_bar,
            text="Log ▴",
            command=self.toggle_log_drawer,
            variant="tertiary",
            height=26,
            width=66,
            bg_role="sidebar_bg",
            tooltip="Show or hide the timestamped console log drawer",
        )
        self.btn_log_toggle.pack(side=tk.RIGHT, padx=(8, 0))

        self.progress = ttk.Progressbar(
            self.status_bar,
            mode="determinate",
            maximum=100,
            value=0,
            length=190,
            style="Studio.Horizontal.TProgressbar",
        )
        self.progress.pack(side=tk.RIGHT, pady=12)

    def toggle_log_drawer(self):
        self.log_drawer_open = not self.log_drawer_open
        if self.log_drawer_open:
            self.log_drawer_outer.pack(fill=tk.X, side=tk.BOTTOM, before=self.status_bar)
            self.btn_log_toggle.configure(text="Log ▾")
        else:
            self.log_drawer_outer.pack_forget()
            self.btn_log_toggle.configure(text="Log ▴")

    # ---------- Screen Navigation ----------
    def _on_nav_click(self, key: str):
        item = self._nav_items.get(key)
        if item and item._locked:
            reason = item._lock_reason or "Complete previous steps first."
            self.toast.show(reason, "warning")
            return
        self.show_screen(key)

    def show_screen(self, key: str):
        if key not in self._screens:
            return
        self.active_screen = key
        for k, fr in self._screens.items():
            if k == key:
                fr.pack(fill=tk.BOTH, expand=True)
            else:
                fr.pack_forget()

        title, sub = SCREEN_META[key]
        self.screen_title_var.set(title)
        self.screen_sub_var.set(sub)
        self._update_sidebar_states()

        # Footer Next / Back visibility
        idx = SCREEN_ORDER.index(key)
        self.btn_back_step.configure(state=tk.NORMAL if idx > 0 else tk.DISABLED)
        if key in ("draw", "settings", "log_help"):
            next_label = "Back to Image →" if key != "draw" else "View Logs →"
        else:
            next_label = "Next step →"
        self.btn_next_step.configure(text=next_label)
        self._update_draw_summary()

    def _go_next_step(self):
        if self.active_screen in ("settings", "log_help"):
            self.show_screen("image")
            return
        if self.active_screen == "image" and not self._validate_selected_image(show_popup=True):
            self.toast.show("Please select a valid portrait image (>128 px) first.", "warning")
            return
        idx = SCREEN_ORDER.index(self.active_screen)
        next_key = SCREEN_ORDER[(idx + 1) % len(SCREEN_ORDER)]
        if next_key == "draw" and not self.dexarm_connected:
            self.toast.show("DexArm is offline — connect in Arm & Touch Height or proceed with Generate.", "warning")
            self.show_screen("generate")
            return
        if not self.image_valid:
            self.toast.show("Select a valid portrait image (>128 px) first.", "warning")
            self.show_screen("image")
            return
        self.show_screen(next_key)

    def _go_prev_step(self):
        idx = SCREEN_ORDER.index(self.active_screen)
        if idx > 0:
            self.show_screen(SCREEN_ORDER[idx - 1])

    def _update_sidebar_states(self):
        gen_done = self.step_status_vars["gcode"].get() == "Done"
        draw_done = self.step_status_vars["send"].get() == "Done"
        need_img_reason = "Select a valid portrait image (>128 px) in Step 1 first."

        self._nav_items["image"].set_flags(
            active=(self.active_screen == "image"),
            done=self.image_valid,
        )
        self._nav_items["arm"].set_flags(
            active=(self.active_screen == "arm"),
            done=self.image_valid and (self.dexarm_connected or self.z_calibrated),
            locked=(not self.image_valid),
            lock_reason=need_img_reason,
        )
        self._nav_items["size"].set_flags(
            active=(self.active_screen == "size"),
            done=self.image_valid,
            locked=(not self.image_valid),
            lock_reason=need_img_reason,
        )
        self._nav_items["generate"].set_flags(
            active=(self.active_screen == "generate"),
            done=gen_done,
            locked=(not self.image_valid),
            lock_reason=need_img_reason,
        )
        draw_locked = (not self.image_valid) or (not self.dexarm_connected)
        draw_lock_reason = (
            need_img_reason
            if not self.image_valid
            else "Connect Rotrics DexArm in Arm & Touch Height or bottom connection card first."
        )
        self._nav_items["draw"].set_flags(
            active=(self.active_screen == "draw"),
            done=draw_done,
            locked=draw_locked,
            lock_reason=draw_lock_reason,
        )
        self._nav_items["settings"].set_flags(active=(self.active_screen == "settings"))
        self._nav_items["log_help"].set_flags(active=(self.active_screen == "log_help"))

    def _update_draw_summary(self):
        try:
            zd = f"{float(self.z_down_var.get()):.2f} mm"
            zu = f"{float(self.z_up_var.get()):.2f} mm"
            cx = f"{float(self.center_x_var.get()):.1f}"
            cy = f"{float(self.center_y_var.get()):.1f}"
        except Exception:
            zd, zu, cx, cy = "--", "--", "--", "--"
        name = self.person_name_var.get().strip() or "(none)"
        self.draw_summary_var.set(
            f"Port:     {self.port_var.get()} ({'Connected' if self.dexarm_connected else 'Offline'})\n"
            f"Z Down:   {zd}   |   Z Up: {zu}\n"
            f"Center:   ({cx}, {cy}) mm\n"
            f"Size:     {self.draw_size_var.get():.0f} mm   |   Dry Run: {'ON' if self.dry_run_var.get() else 'OFF'}\n"
            f"Caption:  {name}"
        )

    def _reset_calibration_defaults(self):
        self.z_down_var.set(DEFAULT_Z_DOWN)
        self.z_up_var.set(DEFAULT_Z_UP)
        self.center_x_var.set(DEFAULT_CENTER_X)
        self.center_y_var.set(DEFAULT_CENTER_Y)
        self.toast.show("Restored default Z & Center coordinates.", "info")

    # ---------- Worker & Core Actions (Unchanged Behaviour) ----------
    def _ensure_worker_process(self, preload: bool = True):
        if self._destroyed:
            return
        if self.worker_proc is not None and self.worker_proc.is_alive():
            return
        self.worker_cmd_q = self.worker_ctx.Queue()
        self.worker_evt_q = self.worker_ctx.Queue()
        self.worker_proc = self.worker_ctx.Process(
            target=pipeline_worker.worker_main,
            args=(self.worker_cmd_q, self.worker_evt_q, preload),
            daemon=True,
        )
        self.worker_proc.start()

    def _shutdown_worker_process(self, terminate_now: bool = False):
        proc = self.worker_proc
        cmd_q = self.worker_cmd_q
        self.worker_proc = None
        self.worker_cmd_q = None
        self.worker_evt_q = None
        if proc is None:
            return
        try:
            if not terminate_now and cmd_q is not None and proc.is_alive():
                cmd_q.put(("quit",))
                proc.join(timeout=0.5)
            if proc.is_alive():
                proc.terminate()
                proc.join(timeout=0.5)
        except Exception:
            pass

    def _log(self, msg: str):
        stamp = time.strftime("%H:%M:%S")
        self.log_text.configure(state=tk.NORMAL)
        self.log_text.insert(tk.END, f"[{stamp}] {msg}\n")
        self.log_text.see(tk.END)
        self.log_text.configure(state=tk.DISABLED)

    def _set_status(self, message: str, chip_text: str, tone: str):
        self.status_banner_var.set(message)
        self.status_chip.set_status(chip_text, tone)
        self.status_chip_bar.set_status(chip_text, tone)

    def _browse_image(self):
        path = filedialog.askopenfilename(
            title="Select Human Face Image (> 128px)",
            initialdir=str(self.dataset_dir if self.dataset_dir.exists() else Path.home()),
            filetypes=[
                ("Image Files", "*.jpg *.jpeg *.png *.bmp *.webp"),
                ("All Files", "*.*"),
            ],
        )
        if not path:
            return
        self.image_path_var.set(path)
        self._validate_selected_image(show_popup=True)

    def _clear_input_preview(self):
        self.generated_images.pop("input", None)
        self.thumb_refs.pop("input", None)
        if self.selected_slot == "input":
            self.main_preview_ref = None
        self._redraw_all_thumb_cards()
        self._render_viewer()

    def _validate_selected_image(self, show_popup: bool = False) -> bool:
        raw = self.image_path_var.get().strip()
        if not raw:
            self.image_valid = False
            self.image_info_var.set("No image selected — please browse or enter an image file.")
            self.img_info_lbl.configure(fg=self.pal.danger if show_popup else self.pal.text_secondary)
            self.inp_image_path.set_error("Image required" if show_popup else "")
            self._clear_input_preview()
            self._update_sidebar_states()
            if show_popup:
                messagebox.showwarning("Image Required", "Please select a portrait image (> 128 px) before continuing.")
            return False
        p = Path(raw)
        if not p.exists():
            self.image_valid = False
            self.image_info_var.set(f"File not found: {p.name}")
            self.img_info_lbl.configure(fg=self.pal.danger)
            self.inp_image_path.set_error("File not found")
            self._clear_input_preview()
            self._update_sidebar_states()
            if show_popup:
                messagebox.showerror("Image Not Found", f"Could not find file:\n{p}")
            return False
        try:
            with Image.open(p) as im:
                w, h = im.size
        except Exception as exc:
            self.image_valid = False
            self.image_info_var.set(f"Invalid image file: {exc}")
            self.img_info_lbl.configure(fg=self.pal.danger)
            self.inp_image_path.set_error("Unreadable image file")
            self._clear_input_preview()
            self._update_sidebar_states()
            if show_popup:
                messagebox.showerror("Invalid Image", f"Could not read image:\n{exc}")
            return False

        if w <= 128 or h <= 128:
            self.image_valid = False
            msg = f"Invalid size: {w}x{h}px — width and height must both be > 128px."
            self.image_info_var.set(msg)
            self.img_info_lbl.configure(fg=self.pal.danger)
            self.inp_image_path.set_error("Width and height must both exceed 128 px")
            self._clear_input_preview()
            self._update_sidebar_states()
            if show_popup:
                messagebox.showerror("Image Too Small", msg)
            return False

        self.image_valid = True
        self.inp_image_path.set_error("")
        self.image_info_var.set(f"✓ Valid resolution: {w}×{h} px (> 128 px). Human face verified in Step 1.")
        self.img_info_lbl.configure(fg=self.pal.success_text)
        self._set_generated_image("input", p, select=True)
        self._update_sidebar_states()
        return True

    def _clamp_draw_size(self) -> float:
        try:
            val = float(self.draw_size_var.get())
        except (tk.TclError, ValueError):
            val = 140.0
        val = max(MIN_DRAW_SIZE_MM, min(MAX_DRAW_SIZE_MM, val))
        self.draw_size_var.set(round(val, 1))
        return val

    def _refresh_ports(self):
        detected = Send_GCode.list_detected_ports()
        candidates = Send_GCode.list_candidate_dexarm_ports(preferred_port=self.port_var.get())
        summary = (
            f"All COM ports: {', '.join(detected) if detected else 'none'} | "
            f"USB candidates: {', '.join(candidates) if candidates else 'none'}"
        )
        self.port_status_var.set(summary)

    def _update_action_buttons(self):
        if self.is_busy:
            self.btn_run_all.configure(state=tk.DISABLED)
            self.btn_process_only.configure(state=tk.DISABLED)
            self.btn_send_only.configure(state=tk.DISABLED)
            self.btn_home.configure(state=tk.DISABLED)
            self.btn_draw_home.configure(state=tk.DISABLED)
            self.btn_jog_z.configure(state=tk.DISABLED)
            self.btn_detect_dexarm.configure(state=tk.DISABLED)
            self.btn_sidebar_conn.configure(state=tk.DISABLED)
            self.btn_stop.configure(state=tk.NORMAL)
            if not self.btn_stop.winfo_ismapped():
                self.btn_stop.pack(fill=tk.X, pady=(0, 8), before=self.footer_next_row)
        else:
            arm_state = tk.NORMAL if self.dexarm_connected else tk.DISABLED
            self.btn_run_all.configure(state=arm_state)
            self.btn_process_only.configure(state=tk.NORMAL)
            self.btn_send_only.configure(state=arm_state)
            self.btn_home.configure(state=arm_state)
            self.btn_draw_home.configure(state=arm_state)
            self.btn_jog_z.configure(state=arm_state)
            self.btn_detect_dexarm.configure(state=tk.NORMAL)
            self.btn_sidebar_conn.configure(state=tk.NORMAL)
            self.btn_stop.configure(state=tk.DISABLED)
            if self.btn_stop.winfo_ismapped():
                self.btn_stop.pack_forget()

    def _set_busy(self, busy: bool):
        self.is_busy = busy
        self._update_action_buttons()

    def _start_dexarm_check_dialog(self):
        if self.startup_dialog is not None and self.startup_dialog.winfo_exists():
            self.startup_dialog.lift()
            return
        self.startup_dialog = DexArmStartupDialog(self)

    def _apply_dexarm_detection_result(self, result: dict):
        connected = bool(result.get("connected"))
        self.dexarm_connected = connected
        self._refresh_ports()
        self._redraw_conn_dot()
        if connected:
            port = result.get("port") or self.port_var.get()
            self.port_var.set(port)
            self.dexarm_conn_var.set("Connected")
            if not self.sidebar_collapsed:
                self.btn_sidebar_conn.configure(text="Re-check")
            self._set_status(f"DexArm detected on {port}", "Connected", "success")
            self._log(f"DexArm detected on {port}.")
            if self.step_status_vars.get("send") and self.step_status_vars["send"].get() == "Offline":
                self.step_status_vars["send"].set("Pending")
        else:
            reason = result.get("reason") or "DexArm not detected."
            self.dexarm_conn_var.set("Offline")
            if not self.sidebar_collapsed:
                self.btn_sidebar_conn.configure(text="Connect")
            self._set_status("No DexArm — Offline mode (Steps 1–4 enabled)", "Offline", "warning")
            self._log(f"{reason} Proceeding without DexArm.")
            if self.step_status_vars.get("send"):
                self.step_status_vars["send"].set("Offline")
        self._update_action_buttons()
        self._update_sidebar_states()
        self._update_draw_summary()
        if self.preload_models:
            self._ensure_worker_process(preload=True)

    def _recheck_dexarm_from_panel(self):
        if self.is_busy:
            return
        if not self._ensure_jog_disconnected():
            return
        self._set_busy(True)
        self._set_status("Checking DexArm connection...", "Working", "accent")
        preferred = self.port_var.get()

        def worker():
            res = Send_GCode.detect_dexarm(preferred_port=preferred)
            self.ui_queue.put(("dexarm_recheck_done", res))

        threading.Thread(target=worker, daemon=True).start()

    def _ensure_jog_disconnected(self) -> bool:
        if self.jog_dialog is not None and self.jog_dialog.winfo_exists() and self.jog_dialog.jogger.is_connected:
            messagebox.showwarning(
                "Jog Window Connected",
                "Please disconnect or finish the Jog Z-Axis window before sending commands to DexArm.",
            )
            self.jog_dialog.lift()
            return False
        return True

    def _open_jog_dialog(self):
        if self.is_busy:
            return
        if self.jog_dialog is not None and self.jog_dialog.winfo_exists():
            self.jog_dialog.lift()
            self.jog_dialog.focus_force()
            return
        try:
            cx = float(self.center_x_var.get())
            cy = float(self.center_y_var.get())
        except (tk.TclError, ValueError):
            cx, cy = DEFAULT_CENTER_X, DEFAULT_CENTER_Y

        self.jog_dialog = JogZAxisDialog(
            parent_gui=self,
            port=self.port_var.get(),
            center_x=cx,
            center_y=cy,
            on_request_z_entry=self._prompt_calculated_z_axis,
        )

    def _prompt_calculated_z_axis(self, last_position: tuple[float, float, float] | None):
        last_z = last_position[2] if last_position is not None else None
        try:
            current_z_down = float(self.z_down_var.get())
        except (tk.TclError, ValueError):
            current_z_down = DEFAULT_Z_DOWN
        try:
            current_z_up = float(self.z_up_var.get())
        except (tk.TclError, ValueError):
            current_z_up = current_z_down + 5.0

        def _apply(new_z_down: float, new_z_up: float):
            self.z_down_var.set(round(new_z_down, 3))
            self.z_up_var.set(round(new_z_up, 3))
            self.z_calibrated = True
            self._log(
                f"Z-Axis calibrated from Jog: Z Down = {new_z_down:.3f} mm, Z Up = {new_z_up:.3f} mm"
            )
            self._set_status(f"Z-Axis updated: Z Down = {new_z_down:.3f} mm", "Ready", "success")
            self.toast.show(f"Applied Z Down = {new_z_down:.3f} mm, Z Up = {new_z_up:.3f} mm", "success")
            self._update_sidebar_states()

        CalculatedZPromptDialog(
            self.root,
            pal=self.pal,
            fonts=self.fonts,
            current_z_down=current_z_down,
            current_z_up=current_z_up,
            last_jog_z=last_z,
            on_apply=_apply,
        )

    def _reset_step_table(self, include_send: bool):
        self.step_timings.clear()
        self.total_time_var.set("Total: --")
        for key, _ in STEP_DEFS:
            if key == "send" and not include_send:
                self.step_status_vars[key].set("Skipped" if self.dexarm_connected else "Offline")
            else:
                self.step_status_vars[key].set("Pending")
            self.step_time_vars[key].set("--")
        self.progress.configure(value=0)
        self._update_sidebar_states()

    def _start_pipeline(self, send_to_arm: bool):
        if self.is_busy:
            return
        if send_to_arm and not self._ensure_jog_disconnected():
            return
        if not self._validate_selected_image(show_popup=True):
            return

        draw_size = self._clamp_draw_size()
        port = self.port_var.get()
        try:
            z_down = float(self.z_down_var.get())
            z_up = float(self.z_up_var.get())
            cx = float(self.center_x_var.get())
            cy = float(self.center_y_var.get())
        except (tk.TclError, ValueError):
            messagebox.showerror("Invalid Settings", "Z Down, Z Up, Center X, and Center Y must be numeric.")
            return

        dry_run = bool(self.dry_run_var.get())
        img_path = Path(self.image_path_var.get().strip())

        self.stop_event.clear()
        self._reset_step_table(include_send=send_to_arm)
        self._set_busy(True)
        self._set_status("Running pipeline...", "Working", "accent")

        self._ensure_worker_process(preload=self.preload_models)
        self.current_run_id += 1
        run_id = self.current_run_id
        self.pending_run_meta = {
            "run_id": run_id,
            "port": port,
            "send_to_arm": send_to_arm,
            "total_start": time.perf_counter(),
            "in_step_5": False,
        }
        self._log(f"=== Starting pipeline for {img_path.name} (size={draw_size:.0f}mm) ===")
        payload = (
            "run",
            {
                "run_id": run_id,
                "img_path": str(img_path),
                "dataset_dir": str(self.dataset_dir),
                "draw_size": draw_size,
                "z_down": z_down,
                "z_up": z_up,
                "cx": cx,
                "cy": cy,
                "dry_run": dry_run,
                "send_to_arm": send_to_arm,
                "person_name": self.person_name_var.get().strip(),
            },
        )
        try:
            self.worker_cmd_q.put(payload)
        except Exception:
            self._shutdown_worker_process(terminate_now=True)
            self._ensure_worker_process(preload=False)
            self.worker_cmd_q.put(payload)

    def _start_send_only(self):
        if self.is_busy:
            return
        if not self._ensure_jog_disconnected():
            return
        gcode_path = self.dataset_dir / "sketch.gcode"
        if not gcode_path.exists():
            messagebox.showerror("Missing G-Code", f"No sketch.gcode found at:\n{gcode_path}\nRun Steps 1–4 first.")
            return

        port = self.port_var.get()
        self.stop_event.clear()
        self._set_busy(True)
        self.step_status_vars["send"].set("Pending")
        self.step_time_vars["send"].set("--")
        self.progress.configure(value=0)
        self._set_status(f"Sending G-Code to DexArm on {port}...", "Working", "accent")

        self.worker_thread = threading.Thread(
            target=self._run_send_only_worker,
            args=(gcode_path, port),
            daemon=True,
        )
        self.worker_thread.start()

    def _start_home(self):
        if self.is_busy:
            return
        if not self._ensure_jog_disconnected():
            return
        port = self.port_var.get()
        self._set_busy(True)
        self._set_status(f"Homing DexArm on {port}...", "Working", "accent")
        threading.Thread(target=self._home_worker, args=(port,), daemon=True).start()

    def _request_stop(self):
        self.stop_event.set()
        self._log("Stop requested...")
        meta = self.pending_run_meta
        if meta is not None and not meta.get("in_step_5"):
            self.pending_run_meta = None
            self.current_run_id += 1
            if self.active_step_key is not None:
                self.step_status_vars[self.active_step_key].set("Stopped")
                self.active_step_key = None
                self.active_step_start = None
            self._shutdown_worker_process(terminate_now=True)
            self._set_busy(False)
            self._set_status("Pipeline stopped by user", "Stopped", "warning")
            self.toast.show("Pipeline stopped by user.", "warning")
            self._log("Pipeline worker stopped by user.")
            # Respawn a clean idle worker without blocking cmd_queue behind slow preloading
            self._ensure_worker_process(preload=False)

    def _run_send_step5_worker(self, gcode_path: Path, port: str, total_start: float):
        try:
            self.ui_queue.put(("step_state", "send", f"Sending ({port})..."))
            t0 = time.perf_counter()
            Send_GCode.send_gcode_file(
                gcode_path,
                port=port,
                log_cb=lambda m: self.ui_queue.put(("log", f"[DexArm {port}] {m}")),
                progress_cb=lambda i, n: self.ui_queue.put(("progress", 85 + int(15 * i / max(1, n)))),
                stop_event=self.stop_event,
            )
            dt = time.perf_counter() - t0
            self.ui_queue.put(("step_done", "send", dt))
            total_dt = time.perf_counter() - total_start
            self.ui_queue.put(("total_time", total_dt))
            self.ui_queue.put(("log", f"=== Pipeline finished in {total_dt:.2f}s ==="))
            self.ui_queue.put(("status", f"Completed in {total_dt:.2f}s", "Ready", "success"))
            self.ui_queue.put(("toast", f"Drawing completed in {total_dt:.1f}s!", "success"))
        except InterruptedError as exc:
            self.ui_queue.put(("step_stopped", "send"))
            self.ui_queue.put(("log", f"Stopped at step 'send': {exc}"))
            self.ui_queue.put(("status", "Pipeline stopped by user", "Stopped", "warning"))
            self.ui_queue.put(("toast", "Drawing stopped by user.", "warning"))
        except Exception as exc:
            self.ui_queue.put(("step_failed", "send"))
            self.ui_queue.put(("log", f"ERROR in step 'send': {exc}"))
            self.ui_queue.put(("status", "Failed at send", "Error", "danger"))
            self.ui_queue.put(("toast", f"Send failed: {exc}", "error"))
            self.ui_queue.put(("error_dialog", "Pipeline Error", str(exc)))
        finally:
            self.pending_run_meta = None
            self.ui_queue.put(("busy", False))

    def _run_send_only_worker(self, gcode_path: Path, port: str):
        try:
            self.ui_queue.put(("step_state", "send", f"Sending ({port})..."))
            t0 = time.perf_counter()
            Send_GCode.send_gcode_file(
                gcode_path,
                port=port,
                log_cb=lambda m: self.ui_queue.put(("log", f"[DexArm {port}] {m}")),
                progress_cb=lambda i, n: self.ui_queue.put(("progress", int(100 * i / max(1, n)))),
                stop_event=self.stop_event,
            )
            dt = time.perf_counter() - t0
            self.ui_queue.put(("step_done", "send", dt))
            self.ui_queue.put(("status", f"G-Code sent on {port} in {dt:.2f}s", "Ready", "success"))
            self.ui_queue.put(("toast", f"G-Code sent on {port} in {dt:.1f}s!", "success"))
        except InterruptedError as exc:
            self.ui_queue.put(("step_stopped", "send"))
            self.ui_queue.put(("log", f"DexArm send stopped ({port}): {exc}"))
            self.ui_queue.put(("status", "Sending stopped by user", "Stopped", "warning"))
            self.ui_queue.put(("toast", "Sending stopped by user.", "warning"))
        except Exception as exc:
            self.ui_queue.put(("step_failed", "send"))
            self.ui_queue.put(("log", f"DexArm send error ({port}): {exc}"))
            self.ui_queue.put(("status", f"Send failed ({port})", "Error", "danger"))
            self.ui_queue.put(("toast", f"Send failed: {exc}", "error"))
            self.ui_queue.put(("error_dialog", "DexArm Communication Error", str(exc)))
        finally:
            self.ui_queue.put(("busy", False))

    def _home_worker(self, port: str):
        try:
            Send_GCode.home_dexarm(
                port=port,
                log_cb=lambda m: self.ui_queue.put(("log", f"[Home {port}] {m}")),
            )
            self.ui_queue.put(("status", f"DexArm homed on {port}", "Ready", "success"))
            self.ui_queue.put(("toast", f"DexArm homed on {port}.", "success"))
        except Exception as exc:
            self.ui_queue.put(("log", f"Home failed ({port}): {exc}"))
            self.ui_queue.put(("status", f"Home failed ({port})", "Error", "danger"))
            self.ui_queue.put(("toast", f"Home failed: {exc}", "error"))
            self.ui_queue.put(("error_dialog", "Home Failed", str(exc)))
        finally:
            self.ui_queue.put(("busy", False))

    def _on_root_destroy(self, event):
        if event.widget is not self.root:
            return
        self._destroyed = True
        for after_id in (self._poll_after_id, self._resize_after_id):
            if after_id is not None:
                try:
                    self.root.after_cancel(after_id)
                except Exception:
                    pass
        self._poll_after_id = None
        self._resize_after_id = None
        self._shutdown_worker_process(terminate_now=False)

    def _drain_worker_events(self):
        evt_q = self.worker_evt_q
        if evt_q is None:
            return
        for _ in range(60):
            try:
                ev = evt_q.get_nowait()
            except queue.Empty:
                break
            except Exception:
                break
            kind = ev[0]
            if kind == "preload_ready":
                self.ui_queue.put(("preload_ready",))
            elif kind == "preload_warning":
                self.ui_queue.put(("status", f"Model preload warning: {ev[1]}", "Warning", "warning"))
            elif kind == "global_log":
                self.ui_queue.put(("log", ev[1]))
            else:
                run_id = ev[1]
                if run_id != self.current_run_id:
                    continue
                if kind == "log":
                    self.ui_queue.put(("log", ev[2]))
                elif kind == "step_state":
                    self.ui_queue.put(("step_state", ev[2], ev[3]))
                elif kind == "step_done":
                    self.ui_queue.put(("step_done", ev[2], ev[3]))
                elif kind == "image":
                    self.ui_queue.put(("image", ev[2], ev[3], ev[4]))
                elif kind == "progress":
                    self.ui_queue.put(("progress", ev[2]))
                elif kind == "pipeline_1_4_done":
                    gcode_path = Path(ev[2])
                    meta = self.pending_run_meta
                    if meta and meta["send_to_arm"]:
                        meta["in_step_5"] = True
                        self.worker_thread = threading.Thread(
                            target=self._run_send_step5_worker,
                            args=(gcode_path, meta["port"], meta["total_start"]),
                            daemon=True,
                        )
                        self.worker_thread.start()
                    else:
                        total_dt = time.perf_counter() - (meta["total_start"] if meta else time.perf_counter())
                        self.pending_run_meta = None
                        self.ui_queue.put(("total_time", total_dt))
                        self.ui_queue.put(("log", f"=== Pipeline finished in {total_dt:.2f}s ==="))
                        self.ui_queue.put(("status", f"Generated in {total_dt:.2f}s", "Ready", "success"))
                        self.ui_queue.put(("toast", f"Sketch & G-code ready ({total_dt:.1f}s)!", "success"))
                        self.ui_queue.put(("busy", False))
                elif kind == "pipeline_error":
                    _, _, step_key, err = ev
                    self.pending_run_meta = None
                    self.ui_queue.put(("step_failed", step_key))
                    self.ui_queue.put(("log", f"ERROR in step '{step_key}': {err}"))
                    self.ui_queue.put(("status", f"Failed at {step_key}", "Error", "danger"))
                    self.ui_queue.put(("toast", f"Error in {step_key}: {err}", "error"))
                    self.ui_queue.put(("error_dialog", "Pipeline Error", err))
                    self.ui_queue.put(("busy", False))

    def _poll_queue(self):
        if self._destroyed:
            return
        self._drain_worker_events()
        try:
            while True:
                item = self.ui_queue.get_nowait()
                kind = item[0]
                if kind == "log":
                    self._log(item[1])
                elif kind == "status":
                    _, msg, chip_txt, tone = item
                    self._set_status(msg, chip_txt, tone)
                elif kind == "toast":
                    self.toast.show(item[1], item[2])
                elif kind == "preload_ready":
                    if self.dexarm_connected:
                        self._set_status("Ready — AI models loaded", "Ready", "success")
                    else:
                        self._set_status("AI models ready (No DexArm — Offline mode)", "Offline", "warning")
                elif kind == "dexarm_recheck_done":
                    res = item[1]
                    self._set_busy(False)
                    self._apply_dexarm_detection_result(res)
                    if res.get("connected"):
                        self.toast.show(f"Rotrics DexArm detected on {res['port']}.", "success")
                    else:
                        self.toast.show(res.get("reason", "No DexArm detected."), "warning")
                elif kind == "step_state":
                    _, step_key, state_text = item
                    self.step_status_vars[step_key].set(state_text)
                    self.active_step_key = step_key
                    self.active_step_start = time.perf_counter()
                    self._update_sidebar_states()
                elif kind == "step_done":
                    _, step_key, elapsed = item
                    if self.active_step_key == step_key:
                        self.active_step_key = None
                        self.active_step_start = None
                    self.step_timings[step_key] = elapsed
                    self.step_status_vars[step_key].set("Done")
                    self.step_time_vars[step_key].set(f"{elapsed:.2f} s")
                    total_so_far = sum(self.step_timings.values())
                    self.total_time_var.set(f"{total_so_far:.2f} s")
                    self._log(f"[Timing] {dict(STEP_DEFS)[step_key]} completed in {elapsed:.2f} s")
                    self._update_sidebar_states()
                elif kind == "step_failed":
                    _, step_key = item
                    if self.active_step_key == step_key:
                        self.active_step_key = None
                        self.active_step_start = None
                    self.step_status_vars[step_key].set("Failed")
                    self._update_sidebar_states()
                elif kind == "step_stopped":
                    _, step_key = item
                    if self.active_step_key == step_key:
                        self.active_step_key = None
                        self.active_step_start = None
                    self.step_status_vars[step_key].set("Stopped")
                    self._update_sidebar_states()
                elif kind == "total_time":
                    self.total_time_var.set(f"{item[1]:.2f} s")
                elif kind == "progress":
                    self.progress.configure(value=item[1])
                elif kind == "image":
                    _, slot_key, path, select = item
                    self._set_generated_image(slot_key, Path(path), select=select)
                elif kind == "busy":
                    self._set_busy(item[1])
                elif kind == "error_dialog":
                    messagebox.showerror(item[1], item[2])
        except queue.Empty:
            pass
        # Watchdog: if the worker process exited unexpectedly during Steps 1-4, recover instead of hanging busy.
        meta = self.pending_run_meta
        if meta is not None and not meta.get("in_step_5"):
            proc = self.worker_proc
            if proc is not None and not proc.is_alive():
                exitcode = proc.exitcode
                self.pending_run_meta = None
                if self.active_step_key is not None:
                    self.step_status_vars[self.active_step_key].set("Failed")
                    self.active_step_key = None
                    self.active_step_start = None
                self._shutdown_worker_process(terminate_now=True)
                self._set_busy(False)
                self._set_status(f"Worker exited unexpectedly (code={exitcode})", "Error", "danger")
                self._log(f"ERROR: Pipeline worker exited unexpectedly (exitcode={exitcode}).")
                self.toast.show("Pipeline worker stopped unexpectedly. Please retry.", "error")
        if self.active_step_key is not None and self.active_step_start is not None:
            live_elapsed = time.perf_counter() - self.active_step_start
            self.step_time_vars[self.active_step_key].set(f"{live_elapsed:.1f} s")
            total_live = sum(self.step_timings.values()) + live_elapsed
            self.total_time_var.set(f"{total_live:.1f} s")
        if not self._destroyed:
            self._poll_after_id = self.root.after(80, self._poll_queue)

    # ---------- Preview Rendering & Thumbnails ----------
    def _get_cached_rgb_image(self, path: Path) -> tuple[int, int, Image.Image]:
        mtime_ns = path.stat().st_mtime_ns
        key = (str(path), mtime_ns)
        cached = self._image_cache.get(key)
        if cached is not None:
            return cached
        with Image.open(path) as im:
            orig_w, orig_h = im.size
            rgb = ImageOps.exif_transpose(im).convert("RGB")
            if max(rgb.size) > 1200:
                rgb.thumbnail((1200, 1200), Image.Resampling.BILINEAR)
        if len(self._image_cache) >= 12:
            oldest_key = next(iter(self._image_cache))
            self._image_cache.pop(oldest_key, None)
        entry = (orig_w, orig_h, rgb)
        self._image_cache[key] = entry
        return entry

    def _on_viewer_configure(self, event):
        if event.widget is not self.viewer_frame or self._destroyed:
            return
        w, h = event.width, event.height
        last_w, last_h = self._last_viewer_size
        if abs(w - last_w) < 6 and abs(h - last_h) < 6:
            return
        self._last_viewer_size = (w, h)
        if self._resize_after_id is not None:
            try:
                self.root.after_cancel(self._resize_after_id)
            except Exception:
                pass
        self._resize_after_id = self.root.after(120, self._debounced_render_viewer)

    def _debounced_render_viewer(self):
        self._resize_after_id = None
        if not self._destroyed:
            self._render_viewer()

    def _redraw_thumb_card(self, key: str):
        tc = self.thumb_cards.get(key)
        if tc is None:
            return
        p = self.pal
        tc.delete("all")
        tc.configure(bg=p.card_bg)
        w = int(tc.cget("width"))
        h = int(tc.cget("height"))
        selected = (key == self.selected_slot) and (key in self.generated_images)
        outline = p.accent if selected else p.border
        draw_rounded_rect(
            tc,
            1,
            1,
            w - 1,
            h - 1,
            T.THUMB_RADIUS,
            fill=p.input_bg,
            outline=outline,
            width=2 if selected else 1,
        )
        short_map = {
            "input": "Input",
            "aligned": "Aligned",
            "nobg": "No-BG",
            "mask": "Mask",
            "sketch": "Sketch",
            "binary": "Binary",
            "skeleton": "Skeleton",
            "strokes": "Strokes",
            "gcode": "G-Code",
        }
        short = short_map.get(key, key.title())

        photo = self.thumb_refs.get(key)
        if photo is not None:
            tc.create_image(w / 2, (h - 18) / 2 + 2, image=photo)
            tc.create_text(w / 2, h - 10, text=short, fill=p.text_primary, font=self.fonts["caption_bold"])
        else:
            tc.create_text(w / 2, (h - 18) / 2, text="•", fill=p.text_secondary, font=self.fonts["body_bold"])
            tc.create_text(w / 2, h - 12, text=short, fill=p.text_secondary, font=self.fonts["caption"])

    def _redraw_all_thumb_cards(self):
        for key, _ in IMAGE_SLOTS:
            self._redraw_thumb_card(key)

    def _set_generated_image(self, slot_key: str, path: Path, select: bool = False):
        if not path.exists():
            return
        path_str = str(path)
        for k in [k for k in self._image_cache if k[0] == path_str]:
            self._image_cache.pop(k, None)
        self.generated_images[slot_key] = path
        try:
            _, _, rgb = self._get_cached_rgb_image(path)
            self.thumb_refs[slot_key] = _rounded_thumb_photo(rgb, (T.THUMB_WIDTH, T.THUMB_HEIGHT - 6), radius=7)
        except Exception as exc:
            self._log(f"Thumbnail render error ({slot_key}): {exc}")

        if select:
            self.selected_slot = slot_key
        self._redraw_all_thumb_cards()
        if select or self.view_mode_var.get() == "grid":
            self._render_viewer()

    def _select_image_slot(self, slot_key: str):
        if slot_key not in self.generated_images:
            return
        self.selected_slot = slot_key
        if self.view_mode_var.get() == "grid":
            self.view_mode_var.set("focused")
        self._redraw_all_thumb_cards()
        self._render_viewer()

    def _render_viewer(self):
        p = self.pal
        for w in self.viewer_frame.winfo_children():
            w.destroy()

        mode = self.view_mode_var.get()
        if mode == "grid":
            self.active_image_title_var.set("Preview: All Generated Process Images")
            self._render_grid_view()
            return

        path = self.generated_images.get(self.selected_slot)
        if path is None or not path.exists():
            self.active_image_title_var.set("Preview: Waiting for image")
            lbl = tk.Label(
                self.viewer_frame,
                text="Select a human face image (>128 px) and click Generate.",
                bg=p.canvas_bg,
                fg=p.text_secondary,
                font=self.fonts["subtitle"],
            )
            lbl.pack(fill=tk.BOTH, expand=True)
            return

        title = dict(IMAGE_SLOTS)[self.selected_slot]
        vw = max(320, self.viewer_frame.winfo_width() - 20)
        vh = max(240, self.viewer_frame.winfo_height() - 20)
        try:
            orig_w, orig_h, rgb = self._get_cached_rgb_image(path)
            im = rgb.copy()
            im.thumbnail((vw, vh), Image.Resampling.BILINEAR)
            self.main_preview_ref = ImageTk.PhotoImage(im)
            self.active_image_title_var.set(f"{title} ({orig_w}×{orig_h})")
            lbl = tk.Label(self.viewer_frame, image=self.main_preview_ref, bg=p.canvas_bg)
            lbl.pack(fill=tk.BOTH, expand=True)
        except Exception as exc:
            tk.Label(self.viewer_frame, text=f"Preview failed: {exc}", bg=p.canvas_bg, fg=p.danger).pack(
                fill=tk.BOTH, expand=True
            )

    def _render_grid_view(self):
        p = self.pal
        self.grid_refs.clear()
        grid = tk.Frame(self.viewer_frame, bg=p.canvas_bg)
        grid.pack(fill=tk.BOTH, expand=True)

        vw = max(560, self.viewer_frame.winfo_width() - 30)
        vh = max(340, self.viewer_frame.winfo_height() - 30)
        cols = 3
        rows = 3
        cell_w = max(120, vw // cols - 14)
        cell_h = max(90, vh // rows - 34)

        for idx, (key, title) in enumerate(IMAGE_SLOTS):
            r, c = divmod(idx, cols)
            grid.rowconfigure(r, weight=1)
            grid.columnconfigure(c, weight=1)
            cell = tk.Frame(
                grid,
                bg=p.card_bg,
                padx=6,
                pady=6,
                highlightthickness=1,
                highlightbackground=p.accent if key == self.selected_slot else p.border,
            )
            cell.grid(row=r, column=c, padx=4, pady=4, sticky="nsew")

            tk.Label(cell, text=title, bg=p.card_bg, fg=p.text_primary, font=self.fonts["caption_bold"]).pack(fill=tk.X)
            img_path = self.generated_images.get(key)
            if img_path is not None and img_path.exists():
                try:
                    _, _, rgb = self._get_cached_rgb_image(img_path)
                    im = rgb.copy()
                    im.thumbnail((cell_w, cell_h), Image.Resampling.BILINEAR)
                    photo = ImageTk.PhotoImage(im)
                    self.grid_refs.append(photo)
                    lbl = tk.Label(cell, image=photo, bg=p.canvas_bg, cursor="hand2")
                    lbl.pack(fill=tk.BOTH, expand=True, pady=(4, 0))
                    lbl.bind("<Button-1>", lambda _e, k=key: self._select_image_slot(k))
                except Exception:
                    tk.Label(cell, text="Error", bg=p.canvas_bg, fg=p.danger, font=self.fonts["caption"]).pack(
                        fill=tk.BOTH, expand=True, pady=(4, 0)
                    )
            else:
                tk.Label(cell, text="Waiting", bg=p.canvas_bg, fg=p.text_secondary, font=self.fonts["caption"]).pack(
                    fill=tk.BOTH, expand=True, pady=(4, 0)
                )


class DexArmStartupDialog(tk.Toplevel):
    """Startup check dialog: detects DexArm and asks user to proceed or close if absent."""

    def __init__(self, parent_gui: SketchDrawingGUI):
        super().__init__(parent_gui.root)
        self.parent_gui = parent_gui
        self.pal = parent_gui.pal
        self.fonts = parent_gui.fonts
        self.ui_queue: queue.Queue = queue.Queue()
        self.result: dict | None = None
        self._destroyed = False
        self._poll_after_id: str | None = None

        self.title("DexArm Connection Check")
        self.geometry("500x265")
        self.resizable(False, False)
        self.configure(bg=self.pal.app_bg)
        self.transient(parent_gui.root)
        self.grab_set()
        self.protocol("WM_DELETE_WINDOW", self._on_close_window)

        self.heading_var = tk.StringVar(value="Checking Rotrics DexArm Connection...")
        self.detail_var = tk.StringVar(
            value="Scanning USB serial ports to check whether the Rotrics DexArm is connected..."
        )

        self._build_ui()
        self._start_check()
        self._poll_after_id = self.after(50, self._poll_queue)

    def _build_ui(self):
        p = self.pal
        card = RoundedCard(self, pal=p, parent_bg=p.app_bg, fonts=self.fonts, padding=20)
        card.pack(fill=tk.BOTH, expand=True, padx=14, pady=14)
        body = card.body

        self.heading_lbl = tk.Label(
            body,
            textvariable=self.heading_var,
            bg=p.card_bg,
            fg=p.accent,
            font=(self.fonts["body_bold"][0], 13, "bold"),
            anchor="w",
        )
        self.heading_lbl.pack(fill=tk.X)

        self.detail_lbl = tk.Label(
            body,
            textvariable=self.detail_var,
            bg=p.card_bg,
            fg=p.text_primary,
            font=self.fonts["caption"],
            justify=tk.LEFT,
            wraplength=425,
            anchor="w",
        )
        self.detail_lbl.pack(fill=tk.X, pady=(8, 12))

        self.progress = ttk.Progressbar(
            body,
            mode="indeterminate",
            length=300,
            style="Studio.Horizontal.TProgressbar",
        )
        self.progress.pack(fill=tk.X, pady=(0, 14))

        self.btn_frame = tk.Frame(body, bg=p.card_bg)
        self.btn_frame.pack(fill=tk.X, side=tk.BOTTOM)

    def _clear_buttons(self):
        for w in self.btn_frame.winfo_children():
            w.destroy()

    def _start_check(self):
        p = self.pal
        self.result = None
        self.heading_var.set("Checking Rotrics DexArm Connection...")
        self.heading_lbl.configure(fg=p.accent)
        self.detail_var.set("Scanning USB serial ports to check whether the Rotrics DexArm is connected...")
        self._clear_buttons()
        self.progress.pack(fill=tk.X, pady=(0, 14))
        self.progress.start(12)

        preferred = self.parent_gui.port_var.get()

        def worker():
            res = Send_GCode.detect_dexarm(preferred_port=preferred)
            if not self._destroyed:
                self.ui_queue.put(("result", res))

        threading.Thread(target=worker, daemon=True).start()

    def _show_result(self, res: dict):
        p = self.pal
        self.result = res
        self.progress.stop()
        self.progress.pack_forget()
        self._clear_buttons()

        if res.get("connected"):
            port = res.get("port", "")
            fw = res.get("firmware", "").strip()
            self.heading_var.set("Rotrics DexArm Detected!")
            self.heading_lbl.configure(fg=p.success_text)
            msg = f"Rotrics DexArm is connected and detected on {port}."
            if fw:
                msg += f"\n\nFirmware: {fw}"
            self.detail_var.set(msg)

            btn_recheck = RoundedButton(
                self.btn_frame,
                text="Re-check",
                command=self._start_check,
                variant="secondary",
                width=110,
                pal=p,
                parent_bg=p.card_bg,
                fonts=self.fonts,
            )
            btn_recheck.pack(side=tk.LEFT)

            btn_ok = RoundedButton(
                self.btn_frame,
                text="Continue",
                command=self._accept_and_close,
                variant="success",
                width=160,
                pal=p,
                parent_bg=p.card_bg,
                fonts=self.fonts,
            )
            btn_ok.pack(side=tk.RIGHT)
            btn_ok.focus_set()
            self.bind("<Return>", lambda _e: self._accept_and_close())
        else:
            reason = res.get("reason") or "No Rotrics DexArm detected."
            self.heading_var.set("Rotrics DexArm Not Connected")
            self.heading_lbl.configure(fg=p.warning)
            self.detail_var.set(
                f"{reason}\n\n"
                "You can close the app, retry detection after connecting the DexArm, "
                "or proceed without the DexArm (Steps 1–4 remain available)."
            )

            RoundedButton(
                self.btn_frame,
                text="Close App",
                command=self._close_app,
                variant="danger",
                width=112,
                pal=p,
                parent_bg=p.card_bg,
                fonts=self.fonts,
            ).pack(side=tk.LEFT)

            RoundedButton(
                self.btn_frame,
                text="Retry",
                command=self._start_check,
                variant="secondary",
                width=92,
                pal=p,
                parent_bg=p.card_bg,
                fonts=self.fonts,
            ).pack(side=tk.LEFT, padx=(8, 0))

            RoundedButton(
                self.btn_frame,
                text="Proceed Without DexArm",
                command=self._accept_and_close,
                variant="primary",
                width=195,
                pal=p,
                parent_bg=p.card_bg,
                fonts=self.fonts,
            ).pack(side=tk.RIGHT)
            self.unbind("<Return>")

    def _poll_queue(self):
        if self._destroyed:
            return
        try:
            while True:
                item = self.ui_queue.get_nowait()
                if item[0] == "result":
                    self._show_result(item[1])
        except queue.Empty:
            pass
        if not self._destroyed:
            self._poll_after_id = self.after(50, self._poll_queue)

    def _cancel_poll(self):
        if self._poll_after_id is not None:
            try:
                self.after_cancel(self._poll_after_id)
            except Exception:
                pass
            self._poll_after_id = None

    def _accept_and_close(self):
        self._destroyed = True
        self._cancel_poll()
        self.progress.stop()
        res = self.result or {"connected": False, "port": None, "reason": "DexArm not detected."}
        self.parent_gui.startup_dialog = None
        try:
            self.grab_release()
        except Exception:
            pass
        self.destroy()
        self.parent_gui._apply_dexarm_detection_result(res)

    def _close_app(self):
        self._destroyed = True
        self._cancel_poll()
        self.progress.stop()
        self.parent_gui.startup_dialog = None
        try:
            self.grab_release()
        except Exception:
            pass
        self.destroy()
        self.parent_gui.root.destroy()

    def _on_close_window(self):
        if self.result and self.result.get("connected"):
            self._accept_and_close()
        else:
            self._close_app()


class JogZAxisDialog(tk.Toplevel):
    """Interactive DexArm jog window to lower the pen on Z until it touches the paper."""

    def __init__(
        self,
        parent_gui: SketchDrawingGUI,
        port: str,
        center_x: float,
        center_y: float,
        on_request_z_entry,
    ):
        super().__init__(parent_gui.root)
        self.parent_gui = parent_gui
        self.pal = parent_gui.pal
        self.fonts = parent_gui.fonts
        self.port = port
        self.center_x = center_x
        self.center_y = center_y
        self.on_request_z_entry = on_request_z_entry

        self.jogger = Jog.DexArmJogger()
        self.ui_queue: queue.Queue = queue.Queue()
        self.has_interacted = False
        self.command_in_flight = False
        self._destroyed = False
        self._poll_after_id: str | None = None

        self.home_on_connect_var = tk.BooleanVar(value=True)
        self.pos_x_var = tk.StringVar(value="--")
        self.pos_y_var = tk.StringVar(value="--")
        self.pos_z_var = tk.StringVar(value="--")
        self.custom_z_var = tk.StringVar(value="-0.5")
        self.feed_var = tk.StringVar(value=str(Jog.DEFAULT_FEED))
        self.raw_gcode_var = tk.StringVar(value="")

        self.motion_buttons: list[RoundedButton] = []

        self.title("Jog DexArm on Z-Axis — Paper Touch Calibration")
        self.geometry("640x700")
        self.minsize(580, 640)
        self.configure(bg=self.pal.app_bg)
        self.transient(parent_gui.root)
        self.protocol("WM_DELETE_WINDOW", self._on_close_requested)

        self._build_ui()
        self._update_controls_state()
        self._poll_after_id = self.after(60, self._poll_queue)

    def _build_ui(self):
        p = self.pal
        wrap = tk.Frame(self, bg=p.app_bg, padx=16, pady=14)
        wrap.pack(fill=tk.BOTH, expand=True)

        tk.Label(
            wrap,
            text="Jog Arm on Z-Axis",
            bg=p.app_bg,
            fg=p.text_primary,
            font=(self.fonts["title"][0], 18, "bold"),
            anchor="w",
        ).pack(fill=tk.X)
        tk.Label(
            wrap,
            text="Lower Z in small steps until the pen tip just touches the paper, then click 'Done Jogging'.",
            bg=p.app_bg,
            fg=p.text_secondary,
            font=self.fonts["caption"],
            anchor="w",
        ).pack(fill=tk.X, pady=(2, 10))

        # Connection card
        c_conn = RoundedCard(wrap, "Connection", pal=p, parent_bg=p.app_bg, fonts=self.fonts, padding=14)
        c_conn.pack(fill=tk.X, pady=(0, 8))

        conn_top = tk.Frame(c_conn.body, bg=p.card_bg)
        conn_top.pack(fill=tk.X)
        tk.Label(
            conn_top,
            text=f"Port: {self.port} @ {Jog.BAUD} baud",
            bg=p.card_bg,
            fg=p.text_primary,
            font=self.fonts["mono"],
        ).pack(side=tk.LEFT)
        self.conn_chip = StatusChip(
            conn_top,
            text=f"Disconnected ({self.port})",
            tone="warning",
            pal=p,
            parent_bg=p.card_bg,
            fonts=self.fonts,
        )
        self.conn_chip.pack(side=tk.RIGHT)

        conn_btns = tk.Frame(c_conn.body, bg=p.card_bg)
        conn_btns.pack(fill=tk.X, pady=(8, 8))
        self.btn_connect = RoundedButton(
            conn_btns, text="Connect", command=self._connect, variant="primary",
            height=36, width=110, pal=p, parent_bg=p.card_bg, fonts=self.fonts,
        )
        self.btn_connect.pack(side=tk.LEFT, padx=(0, 6))

        self.btn_disconnect = RoundedButton(
            conn_btns, text="Disconnect", command=self._disconnect, variant="secondary",
            height=36, width=110, pal=p, parent_bg=p.card_bg, fonts=self.fonts,
        )
        self.btn_disconnect.pack(side=tk.LEFT, padx=(0, 6))

        btn_home = RoundedButton(
            conn_btns, text="Home (M1112)", command=self._home, variant="secondary",
            height=36, width=130, pal=p, parent_bg=p.card_bg, fonts=self.fonts,
        )
        btn_home.pack(side=tk.LEFT, padx=(0, 6))
        self.motion_buttons.append(btn_home)

        btn_pos = RoundedButton(
            conn_btns, text="Read Pos (M114)", command=self._read_pos, variant="secondary",
            height=36, width=140, pal=p, parent_bg=p.card_bg, fonts=self.fonts,
        )
        btn_pos.pack(side=tk.LEFT)
        self.motion_buttons.append(btn_pos)

        ToggleSwitch(
            c_conn.body,
            text="Initialize pen holder & home on connect (M888 P0 + M1112)",
            variable=self.home_on_connect_var,
            pal=p,
            parent_bg=p.card_bg,
            fonts=self.fonts,
        ).pack(fill=tk.X)

        # Position card
        c_pos = RoundedCard(wrap, "Current Reported Position (M114)", pal=p, parent_bg=p.app_bg, fonts=self.fonts, padding=14)
        c_pos.pack(fill=tk.X, pady=(0, 8))
        pos_row = tk.Frame(c_pos.body, bg=p.card_bg)
        pos_row.pack(fill=tk.X)
        for axis_label, var, fg_col in (
            ("X (mm)", self.pos_x_var, p.text_primary),
            ("Y (mm)", self.pos_y_var, p.text_primary),
            ("Z (mm)", self.pos_z_var, p.accent),
        ):
            cell = tk.Frame(pos_row, bg=p.input_bg, padx=10, pady=6, highlightthickness=1, highlightbackground=p.border)
            cell.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=3)
            tk.Label(cell, text=axis_label, bg=p.input_bg, fg=p.text_secondary, font=self.fonts["caption"]).pack()
            tk.Label(cell, textvariable=var, bg=p.input_bg, fg=fg_col, font=self.fonts["mono_lg"]).pack()

        # Z-Axis Jog card
        c_z = RoundedCard(wrap, "Z-Axis Jog Controls (Negative = Down)", pal=p, parent_bg=p.app_bg, fonts=self.fonts, padding=14)
        c_z.pack(fill=tk.X, pady=(0, 8))

        down_row = tk.Frame(c_z.body, bg=p.card_bg)
        down_row.pack(fill=tk.X, pady=(0, 6))
        tk.Label(down_row, text="Down (-Z):", bg=p.card_bg, fg=p.warning, font=self.fonts["caption_bold"], width=10, anchor="w").pack(side=tk.LEFT)
        for step in (-10.0, -5.0, -1.0, -0.5, -0.1):
            b = RoundedButton(
                down_row, text=f"{step:g} mm", command=lambda d=step: self._jog("Z", d),
                variant="secondary", height=34, width=82, pal=p, parent_bg=p.card_bg, fonts=self.fonts,
            )
            b.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=2)
            self.motion_buttons.append(b)

        up_row = tk.Frame(c_z.body, bg=p.card_bg)
        up_row.pack(fill=tk.X, pady=(0, 8))
        tk.Label(up_row, text="Up (+Z):", bg=p.card_bg, fg=p.success_text, font=self.fonts["caption_bold"], width=10, anchor="w").pack(side=tk.LEFT)
        for step in (0.1, 0.5, 1.0, 5.0, 10.0):
            b = RoundedButton(
                up_row, text=f"+{step:g} mm", command=lambda d=step: self._jog("Z", d),
                variant="secondary", height=34, width=82, pal=p, parent_bg=p.card_bg, fonts=self.fonts,
            )
            b.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=2)
            self.motion_buttons.append(b)

        custom_z_row = tk.Frame(c_z.body, bg=p.card_bg)
        custom_z_row.pack(fill=tk.X)
        cz_inp = LabeledInput(custom_z_row, "Custom Z step", self.custom_z_var, unit="mm", mono=True, pal=p, parent_bg=p.card_bg, fonts=self.fonts, width=120)
        cz_inp.pack(side=tk.LEFT, padx=(0, 8))
        cz_inp.entry.bind("<Return>", lambda _e: self._jog_custom_z())

        btn_cz = RoundedButton(
            custom_z_row, text="Move Z", command=self._jog_custom_z, variant="secondary",
            height=36, width=90, pal=p, parent_bg=p.card_bg, fonts=self.fonts,
        )
        btn_cz.pack(side=tk.LEFT, anchor="s", padx=(0, 12))
        self.motion_buttons.append(btn_cz)

        feed_inp = LabeledInput(custom_z_row, "Feed rate", self.feed_var, unit="mm/m", mono=True, pal=p, parent_bg=p.card_bg, fonts=self.fonts, width=120)
        feed_inp.pack(side=tk.RIGHT)

        # X/Y + Raw G-Code card
        c_xy = RoundedCard(wrap, "X / Y Nudge & Raw G-Code", pal=p, parent_bg=p.app_bg, fonts=self.fonts, padding=14)
        c_xy.pack(fill=tk.X, pady=(0, 8))

        xy_row = tk.Frame(c_xy.body, bg=p.card_bg)
        xy_row.pack(fill=tk.X, pady=(0, 8))
        for label, axis, step in (
            ("X-5", "X", -5.0), ("X-1", "X", -1.0), ("X+1", "X", 1.0), ("X+5", "X", 5.0),
            ("Y-5", "Y", -5.0), ("Y-1", "Y", -1.0), ("Y+1", "Y", 1.0), ("Y+5", "Y", 5.0),
        ):
            b = RoundedButton(
                xy_row, text=label, command=lambda ax=axis, d=step: self._jog(ax, d),
                variant="secondary", height=32, width=48, pal=p, parent_bg=p.card_bg, fonts=self.fonts,
            )
            b.pack(side=tk.LEFT, padx=2)
            self.motion_buttons.append(b)

        btn_center = RoundedButton(
            xy_row, text=f"Center ({self.center_x:g}, {self.center_y:g})",
            command=self._move_to_center, variant="secondary", height=32, width=136,
            pal=p, parent_bg=p.card_bg, fonts=self.fonts,
        )
        btn_center.pack(side=tk.RIGHT)
        self.motion_buttons.append(btn_center)

        raw_row = tk.Frame(c_xy.body, bg=p.card_bg)
        raw_row.pack(fill=tk.X)
        raw_inp = LabeledInput(raw_row, "Raw G-Code command", self.raw_gcode_var, mono=True, pal=p, parent_bg=p.card_bg, fonts=self.fonts)
        raw_inp.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 8))
        raw_inp.entry.bind("<Return>", lambda _e: self._send_raw_gcode())
        btn_raw = RoundedButton(
            raw_row, text="Send", command=self._send_raw_gcode, variant="secondary",
            height=36, width=84, pal=p, parent_bg=p.card_bg, fonts=self.fonts,
        )
        btn_raw.pack(side=tk.RIGHT, anchor="s")
        self.motion_buttons.append(btn_raw)

        # Log console
        self.log_box = ScrolledText(
            wrap,
            height=5,
            bg=p.input_bg,
            fg=p.text_primary,
            insertbackground=p.text_primary,
            relief=tk.FLAT,
            font=self.fonts["mono_sm"],
            state=tk.DISABLED,
        )
        self.log_box.pack(fill=tk.BOTH, expand=True, pady=(0, 10))

        # Footer (Close left, Primary action right)
        footer = tk.Frame(wrap, bg=p.app_bg)
        footer.pack(fill=tk.X)
        RoundedButton(
            footer, text="Close", command=self._on_close_requested, variant="secondary",
            width=110, pal=p, parent_bg=p.app_bg, fonts=self.fonts,
        ).pack(side=tk.LEFT)
        RoundedButton(
            footer,
            text="Done Jogging — Enter Calculated Z-Axis →",
            command=self._finish_and_ask_z,
            variant="success",
            width=340,
            pal=p,
            parent_bg=p.app_bg,
            fonts=self.fonts,
        ).pack(side=tk.RIGHT)

    def _append_log(self, msg: str):
        stamp = time.strftime("%H:%M:%S")
        self.log_box.configure(state=tk.NORMAL)
        self.log_box.insert(tk.END, f"[{stamp}] {msg}\n")
        self.log_box.see(tk.END)
        self.log_box.configure(state=tk.DISABLED)

    def _update_pos_display(self, pos: tuple[float, float, float] | None):
        if pos is None:
            return
        self.pos_x_var.set(f"{pos[0]:.2f}")
        self.pos_y_var.set(f"{pos[1]:.2f}")
        self.pos_z_var.set(f"{pos[2]:.2f}")

    def _update_controls_state(self):
        connected = self.jogger.is_connected
        busy = self.command_in_flight
        self.btn_connect.configure(state=tk.DISABLED if (connected or busy) else tk.NORMAL)
        self.btn_disconnect.configure(state=tk.NORMAL if (connected and not busy) else tk.DISABLED)
        motion_state = tk.NORMAL if (connected and not busy) else tk.DISABLED
        for btn in self.motion_buttons:
            btn.configure(state=motion_state)
        if busy:
            self.conn_chip.set_status(f"Working ({self.port})", "accent")
        elif connected:
            self.conn_chip.set_status(f"Connected ({self.port})", "success")
        else:
            self.conn_chip.set_status(f"Disconnected ({self.port})", "warning")

    def _run_serial_task(self, label: str, fn):
        if self.command_in_flight:
            return
        self.command_in_flight = True
        self._update_controls_state()

        def worker():
            try:
                pos = fn()
                if not self._destroyed:
                    self.ui_queue.put(("pos", pos))
                    self.ui_queue.put(("done", label))
            except Exception as exc:
                if not self._destroyed:
                    self.ui_queue.put(("error", label, str(exc)))

        threading.Thread(target=worker, daemon=True).start()

    def _log_from_worker(self, msg: str):
        if not self._destroyed:
            self.ui_queue.put(("log", msg))

    def _connect(self):
        home_first = bool(self.home_on_connect_var.get())
        self.has_interacted = True

        def task():
            return self.jogger.connect(
                port=self.port,
                baud=Jog.BAUD,
                home_on_connect=home_first,
                log_cb=self._log_from_worker,
            )

        self._append_log(f"Connecting to {self.port} @ {Jog.BAUD} baud...")
        self._run_serial_task("Connect", task)

    def _disconnect(self):
        self.jogger.disconnect()
        self._append_log(f"Disconnected from {self.port}.")
        self._update_controls_state()

    def _home(self):
        self.has_interacted = True
        self._run_serial_task("Home", lambda: self.jogger.home(log_cb=self._log_from_worker))

    def _read_pos(self):
        self._run_serial_task("Read Position", lambda: self.jogger.read_position(log_cb=self._log_from_worker))

    def _get_feed(self) -> int:
        try:
            feed = int(float(self.feed_var.get()))
            return max(60, min(3000, feed))
        except ValueError:
            return Jog.DEFAULT_FEED

    def _jog(self, axis: str, delta: float):
        self.has_interacted = True
        feed = self._get_feed()
        self._run_serial_task(
            f"Jog {axis} {delta:+g}",
            lambda: self.jogger.jog_axis(axis, delta, feed=feed, log_cb=self._log_from_worker),
        )

    def _jog_custom_z(self):
        if not self.jogger.is_connected or self.command_in_flight:
            return
        try:
            delta = float(self.custom_z_var.get().strip())
        except ValueError:
            messagebox.showerror("Invalid Z Step", "Custom Z step must be a number (e.g. -0.5).", parent=self)
            return
        if not math.isfinite(delta):
            messagebox.showerror("Invalid Z Step", "Custom Z step must be a finite number.", parent=self)
            return
        self._jog("Z", delta)

    def _move_to_center(self):
        self.has_interacted = True
        feed = self._get_feed()
        self._run_serial_task(
            "Move to Center",
            lambda: self.jogger.move_to(x=self.center_x, y=self.center_y, feed=feed, log_cb=self._log_from_worker),
        )

    def _send_raw_gcode(self):
        if not self.jogger.is_connected or self.command_in_flight:
            return
        cmd = self.raw_gcode_var.get().strip()
        if not cmd:
            return
        self.has_interacted = True
        self.raw_gcode_var.set("")

        def task():
            self.jogger.send_raw(cmd, log_cb=self._log_from_worker)
            return self.jogger.last_position

        self._run_serial_task(f"Raw: {cmd}", task)

    def _poll_queue(self):
        if self._destroyed:
            return
        try:
            while True:
                item = self.ui_queue.get_nowait()
                kind = item[0]
                if kind == "log":
                    self._append_log(item[1])
                elif kind == "pos":
                    self._update_pos_display(item[1])
                elif kind == "done":
                    self.command_in_flight = False
                    self._update_controls_state()
                elif kind == "error":
                    _, label, err = item
                    self.command_in_flight = False
                    self._append_log(f"ERROR ({label}): {err}")
                    self._update_controls_state()
                    messagebox.showerror("Jog Error", f"{label} failed:\n{err}", parent=self)
        except queue.Empty:
            pass
        if not self._destroyed:
            self._poll_after_id = self.after(60, self._poll_queue)

    def _cancel_poll(self):
        if self._poll_after_id is not None:
            try:
                self.after_cancel(self._poll_after_id)
            except Exception:
                pass
            self._poll_after_id = None

    def _finish_and_ask_z(self):
        last_pos = self.jogger.last_position
        self._destroyed = True
        self._cancel_poll()
        self.jogger.disconnect()
        self.parent_gui.jog_dialog = None
        self.destroy()
        self.on_request_z_entry(last_pos)

    def _on_close_requested(self):
        if self.has_interacted:
            ans = messagebox.askyesnocancel(
                "Enter Calculated Z-Axis",
                "Do you want to enter the Z-axis value you calculated by jogging the arm before closing?",
                parent=self,
            )
            if ans is None:
                return
            if ans:
                self._finish_and_ask_z()
                return
        self._destroyed = True
        self._cancel_poll()
        self.jogger.disconnect()
        self.parent_gui.jog_dialog = None
        self.destroy()


class CalculatedZPromptDialog(tk.Toplevel):
    """Prompts the user to enter the Z-axis value calculated by jogging the arm."""

    def __init__(
        self,
        master: tk.Tk,
        pal: T.ThemePalette,
        fonts: dict[str, tuple],
        current_z_down: float,
        current_z_up: float,
        last_jog_z: float | None,
        on_apply,
    ):
        super().__init__(master)
        self.pal = pal
        self.fonts = fonts
        self.on_apply = on_apply
        self.last_jog_z = last_jog_z

        self.z_down_entry_var = tk.StringVar(value="")
        self.auto_z_up_var = tk.BooleanVar(value=True)
        self.z_up_entry_var = tk.StringVar(value=f"{current_z_up:.3f}")

        self.title("Enter Calculated Z-Axis")
        self.geometry("470x340")
        self.resizable(False, False)
        self.configure(bg=pal.app_bg)
        self.transient(master)
        self.grab_set()
        self.protocol("WM_DELETE_WINDOW", self.destroy)

        self._build_ui(current_z_down)
        self.z_down_entry_var.trace_add("write", lambda *_args: self._sync_z_up())
        self._toggle_z_up_state()

    def _build_ui(self, current_z_down: float):
        p = self.pal
        card = RoundedCard(self, pal=p, parent_bg=p.app_bg, fonts=self.fonts, padding=20)
        card.pack(fill=tk.BOTH, expand=True, padx=14, pady=14)
        body = card.body

        tk.Label(
            body,
            text="Enter Your Calculated Z-Axis",
            bg=p.card_bg,
            fg=p.text_primary,
            font=(self.fonts["title"][0], 14, "bold"),
            anchor="w",
        ).pack(fill=tk.X)

        tk.Label(
            body,
            text="Enter the Z-axis value (in mm) that you calculated by jogging the arm where the pen touches the paper:",
            bg=p.card_bg,
            fg=p.text_secondary,
            font=self.fonts["caption"],
            justify=tk.LEFT,
            wraplength=400,
            anchor="w",
        ).pack(fill=tk.X, pady=(4, 10))

        ref_text = f"Current Z Down: {current_z_down:.3f} mm"
        if self.last_jog_z is not None:
            ref_text += f"  |  Last M114 Z: {self.last_jog_z:.3f} mm"
        ref_row = tk.Frame(body, bg=p.card_bg)
        ref_row.pack(fill=tk.X, pady=(0, 8))
        tk.Label(ref_row, text=ref_text, bg=p.card_bg, fg=p.text_secondary, font=self.fonts["mono_sm"]).pack(side=tk.LEFT)
        if self.last_jog_z is not None:
            RoundedButton(
                ref_row,
                text=f"Use {self.last_jog_z:.2f}",
                command=lambda: self.z_down_entry_var.set(f"{self.last_jog_z:.3f}"),
                variant="tertiary",
                height=24,
                width=92,
                pal=p,
                parent_bg=p.card_bg,
                fonts=self.fonts,
            ).pack(side=tk.RIGHT)

        self.z_inp = LabeledInput(
            body,
            label="Calculated Z-Axis (Z Down)",
            variable=self.z_down_entry_var,
            unit="mm",
            mono=True,
            pal=p,
            parent_bg=p.card_bg,
            fonts=self.fonts,
        )
        self.z_inp.pack(fill=tk.X, pady=(0, 10))
        self.z_entry = self.z_inp.entry
        self.z_entry.focus_set()

        ToggleSwitch(
            body,
            text="Auto-set Z Up = Z Down + 5.0 mm",
            variable=self.auto_z_up_var,
            command=self._toggle_z_up_state,
            pal=p,
            parent_bg=p.card_bg,
            fonts=self.fonts,
        ).pack(fill=tk.X, pady=(0, 8))

        self.z_up_inp = LabeledInput(
            body,
            label="Z Up (pen lifted)",
            variable=self.z_up_entry_var,
            unit="mm",
            mono=True,
            pal=p,
            parent_bg=p.card_bg,
            fonts=self.fonts,
        )
        self.z_up_inp.pack(fill=tk.X, pady=(0, 14))
        self.z_up_entry = self.z_up_inp.entry

        btns = tk.Frame(body, bg=p.card_bg)
        btns.pack(fill=tk.X)
        RoundedButton(
            btns, text="Cancel", command=self.destroy, variant="secondary",
            width=100, pal=p, parent_bg=p.card_bg, fonts=self.fonts,
        ).pack(side=tk.LEFT)
        RoundedButton(
            btns, text="Apply Z-Axis", command=self._submit, variant="primary",
            width=150, pal=p, parent_bg=p.card_bg, fonts=self.fonts,
        ).pack(side=tk.RIGHT)

        self.bind("<Return>", lambda _e: self._submit())
        self.bind("<Escape>", lambda _e: self.destroy())

    def _toggle_z_up_state(self):
        if self.auto_z_up_var.get():
            self._sync_z_up()
            self.z_up_entry.configure(state=tk.DISABLED)
        else:
            self.z_up_entry.configure(state=tk.NORMAL)
        self.z_up_inp._redraw_border()

    def _sync_z_up(self):
        if not self.auto_z_up_var.get():
            return
        try:
            val = float(self.z_down_entry_var.get().strip())
        except ValueError:
            return
        if math.isfinite(val):
            self.z_up_entry_var.set(f"{val + 5.0:.3f}")

    def _submit(self):
        raw_down = self.z_down_entry_var.get().strip()
        if not raw_down:
            self.z_inp.set_error("Please enter the calculated Z-axis value (e.g. -74.5)")
            self.z_entry.focus_set()
            return
        try:
            z_down = float(raw_down)
        except ValueError:
            self.z_inp.set_error("Calculated Z-Axis must be a valid number")
            self.z_entry.focus_set()
            return
        if not math.isfinite(z_down):
            self.z_inp.set_error("Calculated Z-Axis must be a finite number")
            return
        self.z_inp.set_error("")

        if self.auto_z_up_var.get():
            z_up = z_down + 5.0
        else:
            try:
                z_up = float(self.z_up_entry_var.get().strip())
                if not math.isfinite(z_up):
                    raise ValueError
            except ValueError:
                self.z_up_inp.set_error("Z Up must be a valid finite number")
                return
            self.z_up_inp.set_error("")

        self.destroy()
        self.on_apply(z_down, z_up)


def main():
    multiprocessing.freeze_support()
    enable_high_dpi()
    root = tk.Tk()
    SketchDrawingGUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()
