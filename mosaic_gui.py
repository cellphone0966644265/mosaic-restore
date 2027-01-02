#!/opt/ai/venv/bin/python
"""Mosaic Restore GUI — polished standalone Tkinter studio using the shared core.

Design constraints:
  * fixed grid, no page scrolling, fits 1366x768 and 1920x1080 desktops
  * three views: Infer / Train / Projection Inspector (custom segmented nav)
  * preview cards: Mask | Spherical Patch | Restored | Seam Diff
  * compact 2-line activity log + in-app full log viewer (never spawns a terminal)
  * desktop launcher runs with Terminal=false (assets/mosaic-restore.desktop)
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import queue
import sys
import threading
import time
import traceback
from typing import Any

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.env import configure_rocm_env, device_summary, verify_environment  # noqa: E402
from core.telemetry import (  # noqa: E402
    HardwareMonitor,
    format_gpu_telemetry,
    format_system_telemetry,
    telemetry_warn,
)

configure_rocm_env()

import tkinter as tk  # noqa: E402
import tkinter.font as tkfont  # noqa: E402
from tkinter import filedialog, ttk  # noqa: E402

import numpy as np  # noqa: E402
from PIL import Image, ImageDraw, ImageTk  # noqa: E402

# ---------------------------------------------------------------------------
# Theme
# ---------------------------------------------------------------------------
BG = "#090d13"
CHROME = "#0d131c"
SURFACE = "#111822"
SURFACE_2 = "#151f2d"
SURFACE_3 = "#0d141e"
FIELD = "#0b1119"
FIELD_BORDER = "#27364b"
BORDER = "#1e2a3a"
BORDER_SOFT = "#182231"
FG = "#e9f0f8"
FG_SOFT = "#c4d0df"
MUTED = "#8595ab"
FAINT = "#586980"
ACCENT = "#4c9dff"
ACCENT_HI = "#7db9ff"
ACCENT_DIM = "#1c3554"
OK = "#3ddc97"
OK_DIM = "#12251e"
WARN = "#ffb454"
WARN_DIM = "#2a2114"
ERR = "#ff6b7a"
ERR_DIM = "#2b1920"

UI_FONT = "Noto Sans"
MONO_FONT = "Noto Sans Mono"


def font(size: int, weight: str = "normal", family: str = UI_FONT) -> tuple:
    return (family, -int(size), weight)


F_TITLE = font(21, "bold")
F_SUB = font(11)
F_SECTION = font(13, "bold")
F_BODY = font(13)
F_LABEL = font(12)
F_SMALL = font(11)
F_TINY = font(10)
F_TINY_B = font(10, "bold")
F_BOLD = font(13, "bold")
F_BIG = font(19, "bold")
F_VALUE = font(17, "bold")
F_MONO = font(11, family=MONO_FONT)
F_MONO_B = font(11, "bold", family=MONO_FONT)
F_KEY = font(14, "bold", family=MONO_FONT)

# Global pixel scale for HiDPI / Xft.dpi displays.  Tk scales fonts with the
# display DPI, but explicit pixel geometry (paddings, canvas sizes, column
# widths, icons ...) does not, so every such dimension goes through S().
# The factor is detected from real font metrics in MosaicRestoreGUI.__init__.
UI_SCALE = 1.0


def S(value: float) -> int:
    return int(round(float(value) * UI_SCALE))


def SP(value: Any) -> Any:
    """Scale an int or a (left/right, top/bottom) padding tuple."""
    if isinstance(value, (tuple, list)):
        return tuple(SP(v) for v in value)
    if isinstance(value, bool) or value is None or isinstance(value, str):
        return value
    return S(value)


# ---------------------------------------------------------------------------
# Small drawing / button helpers
# ---------------------------------------------------------------------------
def round_rect_points(x1: float, y1: float, x2: float, y2: float, r: float) -> list[float]:
    r = max(0.0, min(float(r), (x2 - x1) / 2.0, (y2 - y1) / 2.0))
    return [
        x1 + r, y1, x2 - r, y1, x2, y1, x2, y1 + r,
        x2, y2 - r, x2, y2, x2 - r, y2, x1 + r, y2,
        x1, y2, x1, y2 - r, x1, y1 + r, x1, y1,
    ]


def draw_round_rect(canvas: tk.Canvas, x1: float, y1: float, x2: float, y2: float, r: float, **kw: Any) -> int:
    # Keep fill="" (Tk's transparent fill for polygons); drop only None values.
    kw = {k: v for k, v in kw.items() if v is not None}
    return canvas.create_polygon(round_rect_points(x1, y1, x2, y2, r), smooth=True, splinesteps=18, **kw)


_BUTTON_KINDS = {
    "primary": dict(bg="#2f7fe8", fg="#ffffff", hover="#4692f5", dbg="#182b45", dfg="#5c718e", font=F_BOLD, padx=16, pady=8),
    "secondary": dict(bg="#1a2534", fg=FG_SOFT, hover="#26364c", dbg="#121a25", dfg="#4e5e73", font=F_LABEL, padx=12, pady=6),
    "ghost": dict(bg=SURFACE, fg=MUTED, hover="#1b2839", dbg=SURFACE, dfg="#3f4e62", font=F_SMALL, padx=10, pady=5),
    "danger": dict(bg="#321d25", fg="#ff9aa5", hover="#482733", dbg="#1d1419", dfg="#6a4a53", font=F_LABEL, padx=12, pady=6),
    "browse": dict(bg="#18222f", fg=FG_SOFT, hover="#243349", dbg="#111822", dfg="#46556a", font=F_BOLD, padx=9, pady=4),
}


def make_button(parent: tk.Widget, text: str, command: Any, kind: str = "secondary", **overrides: Any) -> tk.Button:
    spec = dict(_BUTTON_KINDS[kind])
    spec.update(overrides)
    btn = tk.Button(
        parent, text=text, command=command, relief="flat", bd=0, highlightthickness=0,
        bg=spec["bg"], fg=spec["fg"], activebackground=spec["hover"], activeforeground=spec["fg"],
        disabledforeground=spec["dfg"], font=spec["font"], padx=S(spec["padx"]), pady=S(spec["pady"]),
        cursor="hand2", takefocus=1, highlightbackground=SURFACE, highlightcolor=SURFACE,
    )
    btn._kind = kind
    btn._bg = spec["bg"]
    btn._fg = spec["fg"]
    btn._hover = spec["hover"]
    btn._dbg = spec["dbg"]
    btn._dfg = spec["dfg"]

    def _enter(_e: Any) -> None:
        if str(btn["state"]) != "disabled":
            btn.configure(bg=btn._hover)

    def _leave(_e: Any) -> None:
        if str(btn["state"]) != "disabled":
            btn.configure(bg=btn._bg)

    btn.bind("<Enter>", _enter)
    btn.bind("<Leave>", _leave)
    return btn


def set_btn_enabled(btn: tk.Button, enabled: bool) -> None:
    if enabled:
        btn.configure(state="normal", bg=btn._bg, fg=btn._fg, cursor="hand2")
    else:
        btn.configure(state="disabled", bg=btn._dbg, fg=btn._dfg, cursor="arrow")


def card(parent: tk.Widget, **pack_kw: Any) -> tuple[tk.Frame, tk.Frame]:
    """Return (outer border frame, inner padded frame)."""
    outer = tk.Frame(parent, bg=SURFACE, highlightbackground=BORDER, highlightthickness=1, bd=0)
    inner = tk.Frame(outer, bg=SURFACE)
    kw = dict(pack_kw)
    for key in ("padx", "pady", "ipadx", "ipady"):
        if key in kw:
            kw[key] = SP(kw[key])
    inner.pack(fill="both", expand=True, **kw)
    return outer, inner


def section_header(parent: tk.Widget, title: str, *, right: str | None = None, bg: str = SURFACE) -> tuple[tk.Frame, tk.Label]:
    row = tk.Frame(parent, bg=bg)
    bar = tk.Canvas(row, width=S(4), height=S(16), bg=bg, highlightthickness=0, bd=0)
    bar.create_rectangle(0, 0, S(4), S(16), fill=ACCENT, outline="")
    bar.pack(side="left", padx=(0, S(8)))
    tk.Label(row, text=title, bg=bg, fg=FG, font=F_SECTION).pack(side="left")
    right_lbl = tk.Label(row, text=right or "", bg=bg, fg=FAINT, font=F_SMALL)
    if right is not None:
        right_lbl.pack(side="right")
    return row, right_lbl


# ---------------------------------------------------------------------------
# Widgets
# ---------------------------------------------------------------------------
class StatusPill(tk.Canvas):
    """Rounded status chip drawn on a Canvas."""

    def __init__(self, master: tk.Widget, *, bg: str = CHROME, height: int = 28) -> None:
        self._font = tkfont.Font(family=UI_FONT, size=-12)
        h = max(S(height), int(self._font.metrics("linespace")) + S(8))
        super().__init__(master, height=h, bg=bg, highlightthickness=0, bd=0)
        self._h = h
        self._text = ""
        self._fg = MUTED
        self._fill = "#141c27"
        self._dot = MUTED
        self.set("Checking GPU…", color=MUTED, fill="#141c27", dot=MUTED)

    def set(self, text: str, color: str = OK, fill: str | None = None, dot: str | None = None) -> None:
        self._text = text
        self._fg = color
        self._dot = dot or color
        self._fill = fill or "#12231d"
        w = self._font.measure(text) + S(44)
        self.configure(width=w)
        self.delete("all")
        draw_round_rect(self, S(1), S(1), w - S(1), self._h - S(1), (self._h - S(2)) / 2.0, fill=self._fill, outline="#203045")
        cy = self._h / 2.0
        self.create_oval(S(13), cy - S(3.5), S(20), cy + S(3.5), fill=self._dot, outline="")
        self.create_text(S(29), cy, text=text, anchor="w", fill=self._fg, font=self._font)


class RoundedProgress(tk.Canvas):
    def __init__(self, master: tk.Widget, *, bg: str = SURFACE, height: int = 10) -> None:
        h = S(height)
        super().__init__(master, height=h, bg=bg, highlightthickness=0, bd=0)
        self._value = 0.0
        self._done = False
        self._h = h
        self.bind("<Configure>", lambda _e: self._redraw())

    def set(self, value: float, done: bool = False) -> None:
        self._value = max(0.0, min(100.0, float(value)))
        self._done = bool(done)
        self._redraw()

    def _redraw(self) -> None:
        self.delete("all")
        w = max(12, self.winfo_width())
        h = self._h
        r = h / 2.0
        draw_round_rect(self, 0.5, 0.5, w - 0.5, h - 0.5, r, fill="#0a1018", outline="#1b2839")
        if self._value > 0:
            fw = max(h, (w - 1.0) * self._value / 100.0)
            col = OK if self._done else ACCENT
            draw_round_rect(self, 0.5, 0.5, min(w - 0.5, fw + 0.5), h - 0.5, r, fill=col, outline="")


class CheckBox(tk.Frame):
    def __init__(self, master: tk.Widget, text: str, variable: tk.BooleanVar, *, bg: str = SURFACE, fg: str = FG_SOFT, command: Any = None) -> None:
        super().__init__(master, bg=bg, cursor="hand2", takefocus=0)
        self.var = variable
        self.command = command
        self._bg = bg
        self._hover = False
        self.box = tk.Canvas(self, width=S(18), height=S(18), bg=bg, highlightthickness=0, bd=0, cursor="hand2")
        self.box.pack(side="left")
        self.label = tk.Label(self, text=text, bg=bg, fg=fg, font=F_LABEL, cursor="hand2")
        self.label.pack(side="left", padx=(S(7), 0))
        for w in (self, self.box, self.label):
            w.bind("<Button-1>", self._toggle)
            w.bind("<Enter>", lambda _e: self._set_hover(True))
            w.bind("<Leave>", lambda _e: self._set_hover(False))
        self.var.trace_add("write", lambda *_: self._draw())
        self._draw()

    def _set_hover(self, value: bool) -> None:
        self._hover = value
        self._draw()

    def _toggle(self, _e: Any = None) -> None:
        self.var.set(not bool(self.var.get()))
        if self.command:
            self.command()

    def _draw(self) -> None:
        c = self.box
        c.delete("all")
        if bool(self.var.get()):
            draw_round_rect(c, S(1), S(1), S(17), S(17), S(5), fill=ACCENT, outline="")
            c.create_line(S(4.6), S(9.2), S(8.0), S(12.6), S(13.6), S(5.8), fill="#06121f", width=max(1, S(2.2)), capstyle="round", joinstyle="round")
            self.label.configure(fg=FG)
        else:
            border = ACCENT if self._hover else FIELD_BORDER
            draw_round_rect(c, S(1.5), S(1.5), S(16.5), S(16.5), S(4.5), fill=FIELD, outline=border, width=max(1, S(1.2)))
            self.label.configure(fg=FG_SOFT)


class SegmentedControl(tk.Frame):
    def __init__(self, master: tk.Widget, options: list[tuple[str, str]], variable: tk.StringVar, *, bg: str = SURFACE, command: Any = None) -> None:
        super().__init__(master, bg=FIELD, highlightthickness=1, highlightbackground=FIELD_BORDER, bd=0)
        self.var = variable
        self.command = command
        self._enabled = True
        self.buttons: dict[str, tk.Button] = {}
        for i, (value, label) in enumerate(options):
            b = tk.Button(
                self, text=label, relief="flat", bd=0, highlightthickness=0, font=F_LABEL,
                padx=S(10), pady=S(5), cursor="hand2", command=lambda v=value: self._select(v),
            )
            b.grid(row=0, column=i, sticky="nsew", padx=(S(2) if i == 0 else S(1), S(2) if i == len(options) - 1 else S(1)), pady=S(2))
            self.columnconfigure(i, weight=1, uniform="seg")
            self.buttons[value] = b
        self.var.trace_add("write", lambda *_: self._refresh())
        self._refresh()

    def _select(self, value: str) -> None:
        if not self._enabled or self.var.get() == value:
            return
        self.var.set(value)
        if self.command:
            self.command()

    def _refresh(self) -> None:
        cur = self.var.get()
        for value, b in self.buttons.items():
            active = value == cur
            b.configure(
                bg="#233650" if active else FIELD,
                fg="#a9d1ff" if active else MUTED,
                activebackground="#2b4162" if active else "#131c28",
                activeforeground="#d6ebff" if active else FG,
                state="normal" if self._enabled else "disabled",
                cursor="hand2" if self._enabled else "arrow",
            )

    def set_enabled(self, enabled: bool) -> None:
        self._enabled = bool(enabled)
        self._refresh()


class PrefixedEntry(tk.Frame):
    """Input box with a small inline prefix label (W, H, Chunk, LR …)."""

    def __init__(self, master: tk.Widget, prefix: str, variable: tk.StringVar, *, bg: str = SURFACE, width: int = 4) -> None:
        super().__init__(master, bg=FIELD, highlightthickness=1, highlightbackground=FIELD_BORDER, highlightcolor=ACCENT, bd=0)
        self._outer_bg = bg
        self.prefix = tk.Label(self, text=prefix, bg=FIELD, fg=FAINT, font=F_TINY, padx=0, pady=0)
        self.prefix.pack(side="left", padx=(S(8), S(4)))
        self.entry = tk.Entry(
            self, textvariable=variable, bg=FIELD, fg=FG, insertbackground=FG, relief="flat", bd=0,
            highlightthickness=0, font=F_BODY, width=width, selectbackground=ACCENT_DIM, selectforeground=FG,
        )
        self.entry.pack(side="left", fill="x", expand=True, ipady=S(4), padx=(0, S(6)))
        self.entry.bind("<FocusIn>", lambda _e: self.configure(highlightbackground=ACCENT))
        self.entry.bind("<FocusOut>", lambda _e: self.configure(highlightbackground=FIELD_BORDER))


class StatChip(tk.Frame):
    def __init__(self, master: tk.Widget, caption: str, value: str = "—", *, accent: str | None = None) -> None:
        super().__init__(master, bg=SURFACE_3, highlightbackground=BORDER, highlightthickness=1, bd=0)
        tk.Label(self, text=caption.upper(), bg=SURFACE_3, fg=FAINT, font=F_TINY_B).pack(anchor="w", padx=S(10), pady=(S(7), 0))
        self.value_label = tk.Label(self, text=value, bg=SURFACE_3, fg=accent or FG, font=F_VALUE)
        self.value_label.pack(anchor="w", padx=S(10), pady=(0, S(6)))

    def set(self, value: Any) -> None:
        self.value_label.configure(text=str(value))


class MetricTile(tk.Frame):
    def __init__(self, master: tk.Widget, caption: str, *, accent: str | None = None) -> None:
        super().__init__(master, bg=SURFACE_3, highlightbackground=BORDER, highlightthickness=1, bd=0)
        tk.Label(self, text=caption.upper(), bg=SURFACE_3, fg=FAINT, font=F_TINY_B).pack(anchor="w", padx=S(10), pady=(S(8), 0))
        self.value_label = tk.Label(self, text="—", bg=SURFACE_3, fg=accent or FG, font=F_BIG)
        self.value_label.pack(anchor="w", padx=S(10), pady=(S(1), S(8)))

    def set(self, value: str) -> None:
        self.value_label.configure(text=value)


class DeviceBanner(tk.Frame):
    """ROCm device status plus live GPU / system hardware telemetry."""

    def __init__(self, master: tk.Widget, text: str = "Detecting ROCm device…") -> None:
        super().__init__(master, bg=SURFACE_3, highlightbackground=BORDER, highlightthickness=1, bd=0)
        self.columnconfigure(1, weight=1)
        self.dot = tk.Canvas(self, width=S(12), height=S(12), bg=SURFACE_3, highlightthickness=0, bd=0)
        self.dot.grid(row=0, column=0, rowspan=3, padx=(S(10), S(7)), pady=(S(7), S(4)), sticky="n")
        self._dot_id = self.dot.create_oval(S(2), S(2), S(10), S(10), fill=MUTED, outline="")
        self.title = tk.Label(self, text=text, bg=SURFACE_3, fg=FG_SOFT, font=font(12, "bold"), anchor="w", justify="left", wraplength=S(330))
        self.title.grid(row=0, column=1, sticky="ew", padx=(0, S(8)), pady=(S(5), 0))
        self.sub = tk.Label(self, text="", bg=SURFACE_3, fg=MUTED, font=font(10), anchor="w", justify="left", wraplength=S(330))
        self.sub.grid(row=1, column=1, sticky="ew", padx=(0, S(8)), pady=(0, 0))
        self.metrics = tk.Label(self, text="", bg=SURFACE_3, fg=MUTED, font=font(9), anchor="w", justify="left", wraplength=S(330))
        self.metrics.grid(row=2, column=1, sticky="ew", padx=(0, S(8)), pady=(0, S(4)))

    def set(self, title: str, sub: str, ok: bool = True, warn: bool = False) -> None:
        color = OK if ok and not warn else (WARN if warn else ERR)
        self.dot.itemconfigure(self._dot_id, fill=color)
        self.dot.configure(bg=SURFACE_3)
        self.title.configure(text=title, fg=FG_SOFT)
        self.sub.configure(text=sub, fg=color if not ok else MUTED)
        self.metrics.configure(text="", fg=MUTED)

    def set_metrics(self, gpu_line: str, system_line: str = "", *, ok: bool = True, warn: bool = False) -> None:
        color = WARN if warn else (OK if ok else ERR)
        self.dot.itemconfigure(self._dot_id, fill=color)
        self.sub.configure(text=gpu_line, fg=WARN if warn else ACCENT_HI)
        self.metrics.configure(text=system_line, fg=WARN if warn else MUTED)


class PreviewStrip(tk.Frame):
    """Four rounded preview cards: Mask | Spherical Patch | Restored | Seam Diff."""

    PANELS = (
        ("mask", "Mask", "BINARY", "#60a5fa"),
        ("patch", "Spherical Patch", "TANGENT", "#a78bfa"),
        ("restored", "Restored", "RGB", "#34d399"),
        ("seam", "Seam Diff", "HEAT", "#f59e0b"),
    )

    MAGMA = np.array([
        [8, 10, 20], [28, 20, 66], [78, 30, 110], [132, 42, 126],
        [196, 62, 108], [240, 110, 78], [255, 190, 118], [255, 244, 190],
    ], dtype=np.float32)

    def __init__(self, master: tk.Widget) -> None:
        super().__init__(master, bg=SURFACE)
        self._arrays: dict[str, np.ndarray] = {}
        self._photos: dict[str, ImageTk.PhotoImage] = {}
        self._canvases: dict[str, tk.Canvas] = {}
        for col, (key, title, badge, color) in enumerate(self.PANELS):
            self.columnconfigure(col, weight=1, uniform="pv")
            self.rowconfigure(0, weight=1)
            panel = tk.Frame(self, bg=SURFACE_2, highlightbackground="#1f2d40", highlightthickness=1, bd=0)
            panel.grid(row=0, column=col, sticky="nsew", padx=(0 if col == 0 else S(4), 0 if col == 3 else S(4)), pady=0)
            panel.columnconfigure(0, weight=1)
            panel.rowconfigure(1, weight=1)
            head = tk.Frame(panel, bg=SURFACE_2)
            head.grid(row=0, column=0, sticky="ew", padx=S(10), pady=(S(7), S(5)))
            dot = tk.Canvas(head, width=S(8), height=S(8), bg=SURFACE_2, highlightthickness=0, bd=0)
            dot.create_oval(0, 0, S(8), S(8), fill=color, outline="")
            dot.pack(side="left", padx=(0, S(6)))
            tk.Label(head, text=title, bg=SURFACE_2, fg=FG_SOFT, font=font(11, "bold")).pack(side="left")
            tk.Label(head, text=badge, bg=SURFACE_2, fg=FAINT, font=font(9, "bold", MONO_FONT)).pack(side="right")
            canvas = tk.Canvas(panel, bg="#070b10", highlightthickness=0, bd=0, width=S(10), height=S(10))
            canvas.grid(row=1, column=0, sticky="nsew", padx=S(1), pady=(0, S(1)))
            canvas.bind("<Configure>", lambda _e, k=key: self._render(k))
            self._canvases[key] = canvas

    def _prepare_rgb(self, key: str, arr: np.ndarray) -> np.ndarray:
        a = np.asarray(arr)
        if a.dtype != np.uint8:
            a = a.astype(np.float32)
            if float(np.nanmax(a)) <= 1.0:
                a = a * 255.0
            a = np.clip(a, 0, 255).astype(np.uint8)
        if a.ndim == 2:
            a = a[..., None]
        if a.shape[2] == 1:
            a = np.repeat(a, 3, axis=2)
        a = a[..., :3]
        gray = (a[..., 0].astype(np.int16) == a[..., 1].astype(np.int16)) & (a[..., 1].astype(np.int16) == a[..., 2].astype(np.int16))
        if key == "mask" and bool(gray.all()):
            lum = a[..., 0].astype(np.float32) / 255.0
            lo = np.array([9, 16, 28], dtype=np.float32)
            hi = np.array([124, 196, 255], dtype=np.float32)
            return np.clip(lo + lum[..., None] * (hi - lo), 0, 255).astype(np.uint8)
        if key == "seam" and bool(gray.all()):
            lum = np.clip(a[..., 0].astype(np.float32) / 255.0, 0, 1)
            stops = np.linspace(0.0, 1.0, len(self.MAGMA))
            out = np.stack([np.interp(lum, stops, self.MAGMA[:, c]) for c in range(3)], axis=-1)
            return np.clip(out, 0, 255).astype(np.uint8)
        return np.ascontiguousarray(a)

    def _render(self, key: str) -> None:
        canvas = self._canvases[key]
        w, h = canvas.winfo_width(), canvas.winfo_height()
        if w < S(24) or h < S(24):
            return
        canvas.delete("all")
        arr = self._arrays.get(key)
        if arr is None:
            draw_round_rect(canvas, S(8), S(8), w - S(8), h - S(8), S(8), fill="#080d14", outline="#162233", width=S(1))
            canvas.create_text(w // 2, h // 2 - S(8), text="No preview yet", fill="#3f5169", font=F_SMALL)
            canvas.create_text(w // 2, h // 2 + S(10), text="Run inference to populate", fill="#2e3d51", font=F_TINY)
            return
        rgb = self._prepare_rgb(key, arr)
        img = Image.fromarray(rgb, "RGB")
        pad = S(16)
        img.thumbnail((max(S(16), w - pad), max(S(16), h - pad)), Image.LANCZOS)
        base = Image.new("RGB", (w, h), "#070b10")
        iw, ih = img.size
        px, py = (w - iw) // 2, (h - ih) // 2
        mask = Image.new("L", (iw, ih), 0)
        rad = min(S(8), iw // 8, ih // 8)
        ImageDraw.Draw(mask).rounded_rectangle([0, 0, iw - 1, ih - 1], radius=rad, fill=255)
        base.paste(img, (px, py), mask)
        photo = ImageTk.PhotoImage(base)
        self._photos[key] = photo
        canvas.create_image(0, 0, anchor="nw", image=photo)
        draw_round_rect(canvas, px, py, px + iw - 1, py + ih - 1, rad, fill="", outline="#22344b", width=S(1))

    def update_preview(self, preview: dict[str, Any] | None) -> None:
        if not preview:
            return
        mapping = {
            "mask": preview.get("mask_full", preview.get("mask")),
            "patch": preview.get("spherical_patch"),
            "restored": preview.get("restored_full", preview.get("restored", preview.get("frame"))),
            "seam": preview.get("seam_diff"),
        }
        if mapping["seam"] is None and "orig_frame" in preview and "frame" in preview:
            diff = np.abs(preview["frame"].astype(np.float32) - preview["orig_frame"].astype(np.float32)) * 4.0
            mapping["seam"] = np.clip(diff, 0, 255).astype(np.uint8)
        changed = False
        for key, arr in mapping.items():
            if arr is not None:
                self._arrays[key] = np.asarray(arr)
                changed = True
        if changed:
            self.render_all()

    def render_all(self) -> None:
        for key in self._canvases:
            self._render(key)

    def show_demo(self) -> None:
        panels = ROOT / "artifacts" / "smoke" / "preview" / "final_panels.png"
        demo: dict[str, np.ndarray] = {}
        try:
            with Image.open(panels) as im:
                arr = np.asarray(im.convert("RGB"))
            if arr.shape[0] >= 64 and arr.shape[1] >= 256:
                q = arr.shape[1] // 4
                for i, key in enumerate(("mask", "patch", "restored", "seam")):
                    demo[key] = np.ascontiguousarray(arr[:, i * q:(i + 1) * q])
        except Exception:
            demo = {}
        if not demo:
            yy, xx = np.mgrid[0:256, 0:256].astype(np.float32)
            lon = (xx / 255.0 - 0.5) * math.pi
            lat = (0.5 - yy / 255.0) * math.pi
            base = np.stack([
                0.45 + 0.25 * np.cos(lon * 2) * np.cos(lat),
                0.45 + 0.28 * np.sin(lon * 3 + lat * 2),
                0.55 + 0.25 * np.cos(lat * 3 - lon),
            ], axis=-1)
            demo["restored"] = np.clip(base * 255, 0, 255).astype(np.uint8)
            m = (((xx - 128) / 70) ** 2 + ((yy - 128) / 55) ** 2 < 1).astype(np.uint8) * 255
            demo["mask"] = np.repeat(m[..., None], 3, axis=2)
            demo["patch"] = demo["restored"][64:192, 64:192]
            demo["seam"] = np.repeat((np.abs(demo["mask"][..., 0].astype(np.int16) - 128) < 60).astype(np.uint8)[..., None] * 255, 3, axis=2)
        self.update_preview({
            "mask": demo.get("mask"), "spherical_patch": demo.get("patch"),
            "restored_full": demo.get("restored"), "seam_diff": demo.get("seam"),
        })


class LogViewer:
    """In-app full log viewer — never spawns a terminal or external editor."""

    def __init__(self, master: tk.Tk, path: str | Path, *, title: str = "Full Log", on_close: Any = None) -> None:
        self.master = master
        self.path = Path(path)
        self.on_close = on_close
        self._last_text = ""
        self._after_id: str | None = None
        top = self.top = tk.Toplevel(master)
        top.title(title)
        top.configure(bg=BG)
        sw, sh = master.winfo_screenwidth(), master.winfo_screenheight()
        w = min(S(900), max(S(620), sw - S(80)))
        h = min(S(580), max(S(360), sh - S(120)))
        x = max(0, master.winfo_rootx() + (master.winfo_width() - w) // 2)
        y = max(0, master.winfo_rooty() + (master.winfo_height() - h) // 2)
        top.geometry(f"{w}x{h}+{x}+{y}")
        top.minsize(S(620), S(360))
        try:
            top.transient(master)
        except tk.TclError:
            pass
        top.rowconfigure(1, weight=1)
        top.columnconfigure(0, weight=1)
        top.protocol("WM_DELETE_WINDOW", self.close)
        top.bind("<Escape>", lambda _e: self.close())

        head = tk.Frame(top, bg=CHROME)
        head.grid(row=0, column=0, sticky="ew")
        head.columnconfigure(0, weight=1)
        left = tk.Frame(head, bg=CHROME)
        left.grid(row=0, column=0, sticky="w", padx=S(16), pady=S(10))
        tk.Label(left, text=title, bg=CHROME, fg=FG, font=font(14, "bold")).pack(anchor="w")
        self.path_label = tk.Label(left, text=str(self.path), bg=CHROME, fg=MUTED, font=F_TINY)
        self.path_label.pack(anchor="w", pady=(S(2), 0))
        btns = tk.Frame(head, bg=CHROME)
        btns.grid(row=0, column=1, sticky="e", padx=S(12), pady=S(10))
        make_button(btns, "Refresh", self.reload, kind="secondary").pack(side="left", padx=S(4))
        make_button(btns, "Copy Path", self._copy_path, kind="secondary").pack(side="left", padx=S(4))
        make_button(btns, "Close", self.close, kind="secondary").pack(side="left", padx=S(4))

        body = tk.Frame(top, bg=SURFACE, highlightbackground=BORDER, highlightthickness=1, bd=0)
        body.grid(row=1, column=0, sticky="nsew", padx=S(12), pady=S(12))
        body.rowconfigure(0, weight=1)
        body.columnconfigure(0, weight=1)
        self.text = tk.Text(
            body, bg="#080c12", fg="#c7d3e3", insertbackground=FG, relief="flat", bd=0,
            highlightthickness=0, font=F_MONO, wrap="none", padx=S(12), pady=S(10), state="disabled",
            selectbackground=ACCENT_DIM, selectforeground=FG,
        )
        self.text.grid(row=0, column=0, sticky="nsew")
        scroll = ttk.Scrollbar(body, orient="vertical", command=self.text.yview, style="Dark.Vertical.TScrollbar")
        scroll.grid(row=0, column=1, sticky="ns")
        self.text.configure(yscrollcommand=scroll.set)
        self.status = tk.Label(top, text="", bg=BG, fg=FAINT, font=F_TINY, anchor="w")
        self.status.grid(row=2, column=0, sticky="ew", padx=S(16), pady=(0, S(8)))
        self.reload()
        self._after_id = top.after(700, self._poll)

    def _read(self) -> str:
        try:
            if not self.path.is_file():
                return ""
            with open(self.path, "r", encoding="utf-8", errors="replace") as fh:
                lines = fh.readlines()
            return "".join(lines[-4000:])
        except Exception as exc:
            return f"(unable to read log: {exc})"

    def reload(self) -> None:
        try:
            if not self.top.winfo_exists():
                return
        except tk.TclError:
            return
        content = self._read()
        if content != self._last_text:
            self._last_text = content
            at_bottom = False
            try:
                at_bottom = self.text.yview()[1] >= 0.995
            except Exception:
                at_bottom = True
            self.text.configure(state="normal")
            self.text.delete("1.0", "end")
            self.text.insert("end", content or "(log is empty)\n")
            self.text.configure(state="disabled")
            if at_bottom:
                self.text.see("end")
        n_lines = content.count("\n")
        self.status.configure(text=f"{n_lines} lines · auto-refresh 0.7s · {self.path}")

    def _poll(self) -> None:
        self.reload()
        try:
            if self.top.winfo_exists():
                self._after_id = self.top.after(700, self._poll)
        except tk.TclError:
            pass

    def _copy_path(self) -> None:
        try:
            self.top.clipboard_clear()
            self.top.clipboard_append(str(self.path))
            self.status.configure(text=f"Copied path: {self.path}")
        except tk.TclError:
            pass

    def close(self) -> None:
        if self._after_id is not None:
            try:
                self.top.after_cancel(self._after_id)
            except tk.TclError:
                pass
            self._after_id = None
        try:
            self.top.destroy()
        except tk.TclError:
            pass
        if self.on_close:
            self.on_close()

    def exists(self) -> bool:
        try:
            return bool(self.top.winfo_exists())
        except tk.TclError:
            return False


# ---------------------------------------------------------------------------
# Application
# ---------------------------------------------------------------------------
def parse_extract_fps(text: str | None) -> float | None:
    """Parse the Train Extract FPS field.

    Blank, ``source`` (default), ``orig`` and Vietnamese ``gốc`` mean keep the
    source video's original FPS and extract every frame.  A positive number
    samples at that FPS to save time/disk when needed.
    """
    raw = (text or "").strip().lower()
    if raw in {"", "source", "src", "orig", "original", "auto", "gốc", "goc"}:
        return None
    try:
        value = float(raw)
    except ValueError as exc:
        raise ValueError("Extract FPS must be 'source' or a positive number") from exc
    if not math.isfinite(value) or value <= 0:
        raise ValueError("Extract FPS must be 'source' or a positive number")
    return value


def parse_steps_per_epoch(text: str | None) -> int:
    """Parse Train Steps: blank/'all'/'auto'/0 means all training chunks."""
    raw = (text or "").strip().lower()
    if raw in {"", "0", "all", "auto", "full"}:
        return 0
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError("Steps must be 'all' or a positive integer") from exc
    if value <= 0:
        return 0
    return value


class MosaicRestoreGUI:
    def __init__(self, master: tk.Tk) -> None:
        self.master = master
        master.title("Mosaic Restore — Spherical Restoration Studio")
        master.configure(bg=BG)
        self._detect_ui_scale()
        sw, sh = master.winfo_screenwidth(), master.winfo_screenheight()
        logical_sw, logical_sh = sw / UI_SCALE, sh / UI_SCALE
        w = S(max(1120.0, min(1400.0, logical_sw - 40.0)))
        h = S(max(640.0, min(820.0, logical_sh - 80.0)))
        x = max(0, (sw - w) // 2)
        y = max(0, (sh - h) // 2)
        master.geometry(f"{w}x{h}+{x}+{y}")
        master.minsize(S(1100), S(620))

        self.queue: queue.Queue = queue.Queue()
        self.cancel_event = threading.Event()
        self.worker: threading.Thread | None = None
        self.running = False
        self._active_job: str | None = None
        self._active_tab = "infer"
        self._log_viewer: LogViewer | None = None
        self._self_test_mode = False
        self.env_ready = False
        self._env_error: str | None = None
        self._device_ok = False
        self._device_short = "CPU"
        self.device_info: dict[str, Any] = {}
        self._hw_monitor: HardwareMonitor | None = None
        self._hw_after_id: str | None = None

        self._init_dirs_and_icons()
        self._setup_style()
        self._build_shell()
        self._build_infer_tab()
        self._build_train_tab()
        self._build_inspector_tab()
        self._load_settings()
        self.show_tab("infer")
        self.master.protocol("WM_DELETE_WINDOW", self._on_close)
        self.master.after(60, self._drain_queue)
        self._start_env_check()
        self._write_log("GUI ready")

    # ------------------------------------------------------------------ setup
    def _detect_ui_scale(self) -> None:
        """Detect effective Xft/DPI scale from real font metrics."""
        global UI_SCALE
        override = os.environ.get("MOSAIC_GUI_SCALE", "").strip()
        if override:
            try:
                UI_SCALE = max(1.0, min(4.0, float(override)))
                return
            except ValueError:
                pass
        scale = 1.0
        try:
            probe = tkfont.Font(root=self.master, family=UI_FONT, size=-13)
            ratio = float(probe.metrics("linespace")) / 18.0
            if ratio >= 1.15:
                scale = round(ratio * 4.0) / 4.0
        except Exception:
            scale = 1.0
        UI_SCALE = max(1.0, min(4.0, scale))

    def _init_dirs_and_icons(self) -> None:
        def writable(p: Path) -> bool:
            try:
                p.mkdir(parents=True, exist_ok=True)
                probe = p / ".write_probe"
                probe.write_text("ok", encoding="utf-8")
                probe.unlink()
                return True
            except Exception:
                return False

        if writable(ROOT / "artifacts" / "logs") and writable(ROOT / "artifacts" / "smoke"):
            self.log_dir = ROOT / "artifacts" / "logs"
            self.out_dir = ROOT / "artifacts" / "smoke"
        else:
            base = Path.home() / "MosaicRestore"
            writable(base / "logs")
            self.log_dir = base / "logs"
            self.out_dir = base
        self.current_log = self.log_dir / "gui.log"
        self._icon_photo = None
        self._window_icon = None
        try:
            im = Image.open(ROOT / "assets" / "icon.png").convert("RGBA")
            icon_px = S(36)
            self._icon_photo = ImageTk.PhotoImage(im.resize((icon_px, icon_px), Image.LANCZOS))
            win_px = S(64)
            self._window_icon = ImageTk.PhotoImage(im.resize((win_px, win_px), Image.LANCZOS))
            self.master.iconphoto(True, self._window_icon)
        except Exception:
            self._icon_photo = None

    def _setup_style(self) -> None:
        style = ttk.Style(self.master)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass
        style.configure(
            "Dark.TCombobox", fieldbackground=FIELD, background=FIELD, foreground=FG,
            arrowcolor=MUTED, bordercolor=FIELD_BORDER, lightcolor=FIELD, darkcolor=FIELD,
            padding=(S(8), S(4)), arrowsize=S(12), font=F_BODY, selectbackground=FIELD, selectforeground=FG,
        )
        style.map(
            "Dark.TCombobox",
            fieldbackground=[("readonly", FIELD), ("disabled", FIELD)],
            background=[("readonly", FIELD), ("active", "#121c29")],
            foreground=[("readonly", FG)],
            arrowcolor=[("active", ACCENT)],
            bordercolor=[("focus", ACCENT), ("active", "#35506f")],
            selectbackground=[("readonly", FIELD)],
            selectforeground=[("readonly", FG)],
        )
        style.configure(
            "Dark.Vertical.TScrollbar", background="#1c293a", troughcolor="#0a1018",
            bordercolor="#0a1018", arrowcolor=MUTED, darkcolor="#1c293a", lightcolor="#1c293a",
            width=S(10), arrowsize=S(10), relief="flat",
        )
        style.map("Dark.Vertical.TScrollbar", background=[("active", "#2a3c55")])
        try:
            self.master.option_add("*TCombobox*Listbox.background", SURFACE_2)
            self.master.option_add("*TCombobox*Listbox.foreground", FG)
            self.master.option_add("*TCombobox*Listbox.selectBackground", ACCENT_DIM)
            self.master.option_add("*TCombobox*Listbox.selectForeground", FG)
            self.master.option_add("*TCombobox*Listbox.font", F_BODY)
        except tk.TclError:
            pass

    def _settings_path(self) -> Path:
        base = getattr(self, "log_dir", ROOT / "artifacts" / "logs").parent
        return base / "gui_settings.json"

    def _collect_settings(self) -> dict[str, Any]:
        data: dict[str, Any] = {}
        for name, val in vars(self).items():
            if name.endswith("_var") and hasattr(val, "get"):
                try:
                    data[name] = val.get()
                except Exception:
                    pass
        return data

    def _load_settings(self) -> None:
        path = self._settings_path()
        if not path.is_file():
            return
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return
        if not isinstance(data, dict):
            return
        for name, value in data.items():
            var = getattr(self, name, None)
            if var is not None and hasattr(var, "set"):
                try:
                    if isinstance(value, bool):
                        var.set(value)
                    else:
                        var.set(str(value))
                except Exception:
                    pass

    def _save_settings(self) -> None:
        path = self._settings_path()
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(self._collect_settings(), ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception:
            pass

    def _on_close(self) -> None:
        self._save_settings()
        try:
            self.master.destroy()
        except Exception:
            pass

    def _build_shell(self) -> None:
        m = self.master
        m.rowconfigure(2, weight=1)
        m.columnconfigure(0, weight=1)
        header = tk.Frame(m, bg=CHROME)
        header.grid(row=0, column=0, sticky="ew")
        header.columnconfigure(1, weight=1)
        left = tk.Frame(header, bg=CHROME)
        left.grid(row=0, column=0, sticky="w", padx=S(18), pady=S(8))
        if self._icon_photo is not None:
            tk.Label(left, image=self._icon_photo, bg=CHROME, bd=0).pack(side="left", padx=(0, S(12)))
        titles = tk.Frame(left, bg=CHROME)
        titles.pack(side="left")
        tk.Label(titles, text="Mosaic Restore", bg=CHROME, fg=FG, font=F_TITLE).pack(anchor="w")
        tk.Label(titles, text="Spherical-first restoration studio", bg=CHROME, fg=MUTED, font=F_SUB).pack(anchor="w")
        self.status_pill = StatusPill(header, bg=CHROME, height=28)
        self.status_pill.grid(row=0, column=2, sticky="e", padx=S(18))

        nav = tk.Frame(m, bg=CHROME)
        nav.grid(row=1, column=0, sticky="ew")
        line = tk.Frame(nav, bg=BORDER, height=S(1))
        line.place(relx=0, rely=1.0, relheight=0, height=S(1), relwidth=1.0, y=-S(1))
        tabs_holder = tk.Frame(nav, bg=CHROME)
        tabs_holder.pack(side="left", padx=S(16), pady=S(8))
        self._nav_btns: dict[str, tk.Button] = {}
        for key, label in (("infer", "Infer"), ("train", "Train"), ("inspect", "Projection Inspector")):
            b = tk.Button(
                tabs_holder, text=label, relief="flat", bd=0, highlightthickness=0, font=font(12, "bold"),
                padx=S(16), pady=S(6), cursor="hand2", command=lambda k=key: self.show_tab(k),
            )
            b.pack(side="left", padx=(0, S(4)))
            b.bind("<Enter>", lambda _e, k=key: self._nav_hover(k, True))
            b.bind("<Leave>", lambda _e, k=key: self._nav_hover(k, False))
            self._nav_btns[key] = b
        tk.Label(nav, text="S²  spherical-first engine", bg=CHROME, fg=FAINT, font=F_MONO).pack(side="right", padx=S(18))

        self.content = tk.Frame(m, bg=BG)
        self.content.grid(row=2, column=0, sticky="nsew", padx=S(16), pady=(S(12), S(12)))
        self.content.rowconfigure(0, weight=1)
        self.content.columnconfigure(0, weight=1)

    def show_tab(self, key: str) -> None:
        frames = {"infer": self.tab_infer, "train": self.tab_train, "inspect": self.tab_inspect}
        if key not in frames:
            return
        self._active_tab = key
        frames[key].tkraise()
        for k, b in self._nav_btns.items():
            active = k == key
            b.configure(
                bg="#1b2d45" if active else CHROME,
                fg="#a9d1ff" if active else MUTED,
                activebackground="#233a58" if active else "#141d2a",
                activeforeground="#d6ebff" if active else FG,
            )
        if key == "inspect":
            self.master.after_idle(self._schedule_inspector)

    def _nav_hover(self, key: str, entering: bool) -> None:
        if key == self._active_tab:
            return
        b = self._nav_btns[key]
        b.configure(bg="#141d2a" if entering else CHROME, fg=FG_SOFT if entering else MUTED)

    # ------------------------------------------------------------------ env
    def _start_env_check(self) -> None:
        def work() -> None:
            try:
                rep = verify_environment()
                di = device_summary()
                self.queue.put(("env", (rep, di)))
            except Exception as exc:
                self.queue.put(("env_error", f"{type(exc).__name__}: {exc}"))

        threading.Thread(target=work, daemon=True).start()

    def _apply_env(self, report: Any, di: dict[str, Any]) -> None:
        v = report.versions
        self.device_info = di or {}
        if v.get("cuda_available"):
            name = str(v.get("device_name") or "GPU")
            arch = v.get("device_arch")
            free = float(self.device_info.get("vram_free_gb", 0.0) or 0.0)
            total = float(self.device_info.get("vram_total_gb", 0.0) or 0.0)
            short = f"{name}" + (f" · {arch}" if arch else "")
            pill = f"{short} · {free:.1f}/{total:.1f} GB free"
            self.status_pill.set(pill, color=OK, fill=OK_DIM)
            runtime = f"HIP {v.get('hip')}" if v.get("hip") else f"CUDA {v.get('cuda_runtime') or '?'}"
            sub = f"{runtime} · torch {v.get('torch')} · VRAM {free:.2f}/{total:.2f} GB free"
            title = name + (f" · {arch}" if arch else "")
            self.infer_device.set(title, sub, ok=True)
            self.train_device.set(title, sub, ok=True)
            self._device_ok = True
            self._device_short = short
            self._start_hw_monitor()
        else:
            self.status_pill.set("GPU unavailable · CPU fallback", color=ERR, fill=ERR_DIM)
            self.infer_device.set("GPU unavailable", "Check the active setup-*.sh environment and GPU permissions", ok=False)
            self.train_device.set("GPU unavailable", "Check the active setup-*.sh environment and GPU permissions", ok=False)
            self._device_ok = False
            self._device_short = "CPU"
        self.env_ready = True

    def _apply_env_error(self, msg: str) -> None:
        self._env_error = msg
        self.status_pill.set("Environment check failed", color=ERR, fill=ERR_DIM)
        self.infer_device.set("Environment check failed", msg[:120], ok=False)
        self.train_device.set("Environment check failed", msg[:120], ok=False)
        self.env_ready = True

    def _start_hw_monitor(self) -> None:
        if self._hw_monitor is None:
            self._hw_monitor = HardwareMonitor()
        self._sample_hardware()
        if self._hw_after_id is None:
            self._schedule_hw_monitor()

    def _schedule_hw_monitor(self) -> None:
        if not self._device_ok:
            return
        try:
            delay = 500 if self.running else 1000
            self._hw_after_id = self.master.after(delay, self._tick_hardware)
        except tk.TclError:
            self._hw_after_id = None

    def _tick_hardware(self) -> None:
        self._hw_after_id = None
        self._sample_hardware()
        self._schedule_hw_monitor()

    def _sample_hardware(self) -> None:
        if self._hw_monitor is None or not self._device_ok:
            return
        try:
            sample = self._hw_monitor.sample()
        except Exception:
            return
        gpu_line = format_gpu_telemetry(sample)
        system_line = format_system_telemetry(sample)
        if not gpu_line and not system_line:
            return
        warn = telemetry_warn(sample)
        self.infer_device.set_metrics(gpu_line or "GPU sensors unavailable", system_line, ok=True, warn=warn)
        self.train_device.set_metrics(gpu_line or "GPU sensors unavailable", system_line, ok=True, warn=warn)
        used, total = sample.get("vram_used_gb"), sample.get("vram_total_gb")
        busy = sample.get("gpu_busy_percent")
        parts = [self._device_short]
        if busy is not None:
            parts.append(f"GPU {float(busy):.0f}%")
        if used is not None and total is not None:
            parts.append(f"VRAM {float(used):.1f}/{float(total):.1f} GB")
        if len(parts) > 1:
            self.status_pill.set(
                " · ".join(parts),
                color=WARN if warn else OK,
                fill=WARN_DIM if warn else OK_DIM,
            )

    def _wait_env_ready(self, timeout: float = 30.0) -> bool:
        t0 = time.time()
        while not self.env_ready and time.time() - t0 < timeout:
            try:
                self.master.update()
            except tk.TclError:
                break
            time.sleep(0.03)
        return self.env_ready

    # ------------------------------------------------------------------ log
    def _write_log(self, line: str) -> None:
        try:
            self.current_log.parent.mkdir(parents=True, exist_ok=True)
            with open(self.current_log, "a", encoding="utf-8") as fh:
                fh.write(f"[{time.strftime('%H:%M:%S')}] {line}\n")
        except Exception:
            pass

    def _set_log2(self, which: str, line: str) -> None:
        label: tk.Label = getattr(self, "infer_log" if which == "infer" else "train_log")
        prev = getattr(self, f"_{which}_log_lines", [])
        prev = (prev + [line])[-2:]
        setattr(self, f"_{which}_log_lines", prev)
        label.configure(text="\n".join(prev))
        self._write_log(line)

    def open_log(self) -> None:
        """Open the full log inside the app (no terminal / external editor)."""
        try:
            self.current_log.parent.mkdir(parents=True, exist_ok=True)
            self.current_log.touch(exist_ok=True)
        except Exception:
            pass
        if self._log_viewer is not None and self._log_viewer.exists():
            self._log_viewer.reload()
            try:
                self._log_viewer.top.lift()
                self._log_viewer.top.focus_set()
            except tk.TclError:
                pass
            return
        self._log_viewer = LogViewer(
            self.master, self.current_log, title=f"Full Log — {self.current_log.name}",
            on_close=self._on_log_closed,
        )

    def _on_log_closed(self) -> None:
        self._log_viewer = None

    # ------------------------------------------------------------------ form helpers
    def _form_label(self, parent: tk.Widget, row: int, text: str) -> tk.Label:
        lbl = tk.Label(parent, text=text, bg=SURFACE, fg=MUTED, font=F_LABEL, anchor="w")
        compact = bool(getattr(self, "_compact_form", False))
        lbl.grid(row=row, column=0, sticky="w", padx=(0, S(10)), pady=S(2 if compact else 3))
        return lbl

    def _entry(self, parent: tk.Widget, var: tk.StringVar, *, font_obj: tuple | None = None) -> tk.Entry:
        e = tk.Entry(
            parent, textvariable=var, bg=FIELD, fg=FG, insertbackground=FG, relief="flat", bd=0,
            highlightthickness=1, highlightbackground=FIELD_BORDER, highlightcolor=ACCENT,
            font=font_obj or F_BODY, selectbackground=ACCENT_DIM, selectforeground=FG, width=1,
        )
        e.bind("<FocusIn>", lambda _e: e.configure(highlightbackground=ACCENT))
        e.bind("<FocusOut>", lambda _e: e.configure(highlightbackground=FIELD_BORDER))
        return e

    def _combo(self, parent: tk.Widget, var: tk.StringVar, values: list[str]) -> ttk.Combobox:
        return ttk.Combobox(parent, textvariable=var, values=values, state="readonly", style="Dark.TCombobox", font=F_BODY, width=1)

    def _browse(self, var: tk.StringVar, label: str, kind: str, *, filetypes: list[tuple[str, str]] | None = None) -> None:
        if kind == "dir":
            path = filedialog.askdirectory(title=label)
        elif kind == "save":
            path = filedialog.asksaveasfilename(title=label, defaultextension=".mp4", filetypes=filetypes or [("Video", "*.mp4 *.mov *.mkv"), ("All files", "*.*")])
        else:
            path = filedialog.askopenfilename(title=label, filetypes=filetypes or [("All files", "*.*")])
        if path:
            var.set(path)

    def _entry_row(self, parent: tk.Widget, row: int, label: str, var: tk.StringVar, *, browse: str | None = None, filetypes: list[tuple[str, str]] | None = None) -> tk.Entry:
        self._form_label(parent, row, label)
        compact = bool(getattr(self, "_compact_form", False))
        e = self._entry(parent, var)
        e.grid(row=row, column=1, columnspan=1 if browse else 2, sticky="ew", pady=S(2 if compact else 3), ipady=S(2 if compact else 3))
        if browse:
            btn = make_button(parent, "…", lambda: self._browse(var, label, browse, filetypes=filetypes), kind="browse")
            btn.grid(row=row, column=2, sticky="e", padx=(S(6), 0), pady=S(2 if compact else 3))
        return e

    def _pair_frame(self, parent: tk.Widget, row: int, label: str) -> tk.Frame:
        self._form_label(parent, row, label)
        frame = tk.Frame(parent, bg=SURFACE)
        frame.grid(row=row, column=1, columnspan=2, sticky="ew", pady=S(4))
        frame.columnconfigure(0, weight=1, uniform="pair")
        frame.columnconfigure(1, weight=1, uniform="pair")
        return frame

    def _prefixed(self, parent: tk.Widget, col: int, prefix: str, var: tk.StringVar, pad_left: int = 0) -> PrefixedEntry:
        w = PrefixedEntry(parent, prefix, var, bg=SURFACE)
        w.grid(row=0, column=col, sticky="ew", padx=(S(pad_left), 0))
        return w

    def _combo_row(self, parent: tk.Widget, row: int, label: str, var: tk.StringVar, values: list[str]) -> ttk.Combobox:
        self._form_label(parent, row, label)
        c = self._combo(parent, var, values)
        c.grid(row=row, column=1, columnspan=2, sticky="ew", pady=S(4), ipady=S(2))
        return c

    def _log_card(self, parent: tk.Widget, which: str) -> tk.Frame:
        outer, inner = card(parent, padx=14, pady=10)
        outer.columnconfigure(0, weight=1)
        head = tk.Frame(inner, bg=SURFACE)
        head.pack(fill="x")
        dot = tk.Canvas(head, width=S(8), height=S(8), bg=SURFACE, highlightthickness=0, bd=0)
        dot.create_oval(0, 0, S(8), S(8), fill=ACCENT, outline="")
        dot.pack(side="left", padx=(0, S(6)))
        tk.Label(head, text="ACTIVITY", bg=SURFACE, fg=FAINT, font=F_TINY_B).pack(side="left")
        make_button(head, "Open Full Log", self.open_log, kind="ghost").pack(side="right")
        box = tk.Frame(inner, bg="#0a1018", highlightbackground=BORDER_SOFT, highlightthickness=1)
        box.pack(fill="x", pady=(S(6), 0))
        label = tk.Label(box, text="Log: ready", bg="#0a1018", fg="#b9c8da", font=F_MONO, anchor="w", justify="left", padx=S(10), pady=S(6))
        label.pack(fill="x")
        label.bind("<Configure>", lambda e, lb=label: lb.configure(wraplength=max(S(120), e.width - S(8))))
        setattr(self, f"{which}_log", label)
        return outer

    # ------------------------------------------------------------------ infer tab
    def _make_tab(self, name: str) -> tk.Frame:
        frame = tk.Frame(self.content, bg=BG, highlightthickness=0, bd=0)
        frame.grid(row=0, column=0, sticky="nsew")
        setattr(self, f"tab_{name}", frame)
        return frame

    def _form_card(self, parent: tk.Widget, title: str, hint: str, *, padx: int = 16, pady: int = 9) -> tk.Frame:
        outer = tk.Frame(parent, bg=SURFACE, highlightbackground=BORDER, highlightthickness=1, bd=0)
        outer.columnconfigure(0, weight=1)
        outer.rowconfigure(0, weight=1)
        inner = tk.Frame(outer, bg=SURFACE)
        inner.grid(row=0, column=0, sticky="nsew", padx=S(padx), pady=S(pady))
        inner.columnconfigure(1, weight=1)
        head, _ = section_header(inner, title, right=hint)
        head.grid(row=0, column=0, columnspan=3, sticky="ew", pady=(0, S(7)))
        return outer, inner

    def _fields3(self, parent: tk.Widget, row: int, label: str, specs: list[tuple[str, tk.StringVar]]) -> tk.Frame:
        self._form_label(parent, row, label)
        compact = bool(getattr(self, "_compact_form", False))
        frame = tk.Frame(parent, bg=SURFACE)
        frame.grid(row=row, column=1, columnspan=2, sticky="ew", pady=S(1 if compact else 2))
        for i, (prefix, var) in enumerate(specs):
            frame.columnconfigure(i, weight=1, uniform="f3")
            self._prefixed(frame, i, prefix, var, pad_left=(0 if i == 0 else 5))
        return frame

    def _fields2(self, parent: tk.Widget, row: int, label: str, left_factory: Any, right_factory: Any) -> tk.Frame:
        self._form_label(parent, row, label)
        compact = bool(getattr(self, "_compact_form", False))
        frame = tk.Frame(parent, bg=SURFACE)
        frame.grid(row=row, column=1, columnspan=2, sticky="ew", pady=S(1 if compact else 2))
        frame.columnconfigure(0, weight=1, uniform="f2")
        frame.columnconfigure(1, weight=1, uniform="f2")
        left = left_factory(frame)
        right = right_factory(frame)
        left.grid(row=0, column=0, sticky="ew", padx=(0, S(4)))
        right.grid(row=0, column=1, sticky="ew", padx=(S(4), 0))
        return frame

    def _build_infer_tab(self) -> None:
        from adapters import list_adapters

        tab = self._make_tab("infer")
        tab.columnconfigure(0, weight=0, minsize=S(392))
        tab.columnconfigure(1, weight=1)
        tab.rowconfigure(0, weight=1)

        self.in_var = tk.StringVar(value=str(self._default_input()))
        self.out_var = tk.StringVar(value=str(self.out_dir / "output_gui.mp4"))
        self.fmt_var = tk.StringVar(value="180-sbs-eqr")
        self.prec_var = tk.StringVar(value="fp32")
        self.ckpt_var = tk.StringVar(value=str(self._default_checkpoint()))
        self.w_var = tk.StringVar(value="")
        self.h_var = tk.StringVar(value="")
        self.fps_var = tk.StringVar(value="")
        self.chunk_var = tk.StringVar(value="2")
        self.tile_var = tk.StringVar(value="32")
        self.thr_var = tk.StringVar(value="0.14")
        self.infer_thr_fixed_var = tk.BooleanVar(value=False)
        self.infer_min_regions_var = tk.StringVar(value="0")
        self.infer_regions_var = tk.StringVar(value="20")
        self.mask_mode_var = tk.StringVar(value="auto")
        self.codec_var = tk.StringVar(value="libx264")
        self.crf_var = tk.StringVar(value="18")
        self.save_prev_var = tk.BooleanVar(value=True)
        self.infer_export_masks_var = tk.BooleanVar(value=False)
        self.infer_export_dir_var = tk.StringVar(value=str(self.out_dir / "mask_exports" / "infer"))
        self.infer_export_stride_var = tk.StringVar(value="1")
        self.strict_var = tk.BooleanVar(value=False)

        outer, inner = self._form_card(tab, "Inference Setup", "S² pipeline")
        outer.grid(row=0, column=0, sticky="nsew", padx=(0, S(12)))
        inner.columnconfigure(1, weight=1)

        r = 1
        self._entry_row(inner, r, "Input video", self.in_var, browse="open", filetypes=[("Video", "*.mp4 *.mov *.mkv *.webm"), ("All files", "*.*")]); r += 1
        self._entry_row(inner, r, "Output video", self.out_var, browse="save"); r += 1

        self._fields2(
            inner, r, "Format / Prec",
            lambda f: self._combo(f, self.fmt_var, list_adapters()),
            lambda f: self._combo(f, self.prec_var, ["fp32", "bf16", "fp16", "auto"]),
        ); r += 1

        self._entry_row(inner, r, "Checkpoint", self.ckpt_var, browse="open", filetypes=[("Checkpoint", "*.pt *.pth *.safetensors"), ("All files", "*.*")]); r += 1

        self._fields3(inner, r, "W / H / FPS", [("W", self.w_var), ("H", self.h_var), ("FPS", self.fps_var)]); r += 1
        self._fields2(
            inner, r, "Chunk / Tile",
            lambda f: PrefixedEntry(f, "CH", self.chunk_var, bg=SURFACE, width=3),
            lambda f: PrefixedEntry(f, "TILE", self.tile_var, bg=SURFACE, width=3),
        ); r += 1
        self._fields2(
            inner, r, "Mask threshold",
            lambda f: PrefixedEntry(f, "THR", self.thr_var, bg=SURFACE, width=4),
            lambda f: CheckBox(f, "Fixed THR", self.infer_thr_fixed_var, bg=SURFACE),
        ); r += 1
        self._fields2(
            inner, r, "Regions min/max",
            lambda f: PrefixedEntry(f, "MIN", self.infer_min_regions_var, bg=SURFACE, width=3),
            lambda f: PrefixedEntry(f, "MAX", self.infer_regions_var, bg=SURFACE, width=3),
        ); r += 1
        self._fields2(
            inner, r, "Mask mode",
            lambda f: self._combo(f, self.mask_mode_var, ["auto", "model", "heuristic"]),
            lambda f: tk.Label(f, text="(dò ô vuông pixelate)", bg=SURFACE, fg=FG_SOFT, font=F_SMALL),
        ); r += 1

        self._fields2(
            inner, r, "Codec / CRF",
            lambda f: self._combo(f, self.codec_var, ["libx264", "libx265", "libvpx-vp9", "mpeg4"]),
            lambda f: PrefixedEntry(f, "CRF", self.crf_var, bg=SURFACE, width=3),
        ); r += 1

        opt_frame = tk.Frame(inner, bg=SURFACE)
        opt_frame.grid(row=r, column=1, columnspan=2, sticky="ew", pady=(S(5), S(2)))
        CheckBox(opt_frame, "Strict format", self.strict_var, bg=SURFACE).pack(side="left", padx=(0, S(14)))
        CheckBox(opt_frame, "Save preview PNG", self.save_prev_var, bg=SURFACE).pack(side="left")
        r += 1
        self._fields2(
            inner, r, "Export masks+frames",
            lambda f: CheckBox(f, "Export mask/frame", self.infer_export_masks_var, bg=SURFACE),
            lambda f: PrefixedEntry(f, "EVERY", self.infer_export_stride_var, bg=SURFACE, width=3),
        ); r += 1
        self._entry_row(inner, r, "Export dir", self.infer_export_dir_var, browse="dir"); r += 1

        self.infer_device = DeviceBanner(inner)
        self.infer_device.grid(row=r, column=0, columnspan=3, sticky="ew", pady=(S(8), S(6)))
        r += 1

        btn_row = tk.Frame(inner, bg=SURFACE)
        btn_row.grid(row=r, column=0, columnspan=3, sticky="ew", pady=(S(3), 0))
        btn_row.columnconfigure(1, weight=1)
        self.btn_dry = make_button(btn_row, "Dry Run", self.dry_run_infer, kind="secondary")
        self.btn_dry.grid(row=0, column=0, sticky="w", padx=(0, S(6)))
        self.btn_start_infer = make_button(btn_row, "Start Restore", self.start_infer, kind="primary")
        self.btn_start_infer.grid(row=0, column=1, sticky="ew", padx=(0, S(6)))
        self.btn_cancel = make_button(btn_row, "Cancel", self.cancel_run, kind="danger")
        self.btn_cancel.grid(row=0, column=2, sticky="e")
        set_btn_enabled(self.btn_cancel, False)
        r += 1

        tk.Label(
            inner, text="Streaming ffmpeg chunks · audio + metadata + color tags preserved",
            bg=SURFACE, fg=FAINT, font=F_TINY, anchor="w",
        ).grid(row=r, column=0, columnspan=3, sticky="ew", pady=(S(8), 0))

        # ---- right column: preview, progress, log
        right = tk.Frame(tab, bg=BG)
        right.grid(row=0, column=1, sticky="nsew")
        right.columnconfigure(0, weight=1)
        right.rowconfigure(0, weight=1)

        prev_outer, prev_inner = card(right, padx=12, pady=10)
        prev_outer.grid(row=0, column=0, sticky="nsew")
        head, _ = section_header(prev_inner, "Live Spherical Preview", right="Mask / Patch / Restored / Seam", bg=SURFACE)
        head.pack(fill="x")
        ctrl = tk.Frame(prev_inner, bg=SURFACE)
        ctrl.pack(fill="x", pady=(S(4),0))
        self.show_preview_var = tk.BooleanVar(value=True)
        CheckBox(ctrl, "Show live preview", self.show_preview_var, command=self._toggle_preview, bg=SURFACE).pack(side="left")
        self.infer_regions_info_var = tk.StringVar(value="Mosaic regions: -")
        tk.Label(ctrl, textvariable=self.infer_regions_info_var, bg=SURFACE, fg=FG_SOFT, font=F_SMALL, anchor="w").pack(side="left", padx=(S(10),0))
        self.preview = PreviewStrip(prev_inner)
        self.preview.pack(fill="both", expand=True, pady=(S(8), 0))

        prog_outer, prog_inner = card(right, padx=14, pady=10)
        prog_outer.grid(row=1, column=0, sticky="ew", pady=(S(10), 0))
        phead, self.infer_phase_label = section_header(prog_inner, "Restoration Progress", right="Idle", bg=SURFACE)
        phead.pack(fill="x")
        self.infer_progress = RoundedProgress(prog_inner, bg=SURFACE, height=10)
        self.infer_progress.pack(fill="x", pady=(S(8), S(8)))
        chips = tk.Frame(prog_inner, bg=SURFACE)
        chips.pack(fill="x")
        self.infer_chips: dict[str, StatChip] = {}
        for key, caption, accent in (
            ("frames", "Frames", ACCENT_HI), ("speed", "Speed", OK),
            ("eta", "ETA", WARN), ("chunks", "Chunks", FG),
        ):
            chip = StatChip(chips, caption, "—", accent=accent)
            chip.pack(side="left", fill="x", expand=True, padx=(0 if key == "frames" else S(4), 0 if key == "chunks" else S(4)))
            self.infer_chips[key] = chip

        self._log_card(right, "infer").grid(row=2, column=0, sticky="ew", pady=(S(10), 0))

    def _default_input(self) -> Path:
        for cand in (self.out_dir / "input_test.mp4", ROOT / "artifacts" / "smoke" / "input_test.mp4"):
            if cand.is_file():
                return cand
        return self.out_dir / "input_test.mp4"

    def _default_dataset_cache(self, video: Path | None = None) -> Path:
        stem = video.stem if video is not None else "dataset"
        return self.out_dir / "datasets" / stem

    def _default_checkpoint(self) -> Path:
        for cand in (self.out_dir / "checkpoints" / "best.pt", ROOT / "artifacts" / "smoke" / "checkpoints" / "best.pt"):
            if cand.is_file():
                return cand
        return self.out_dir / "checkpoints" / "best.pt"

    # ------------------------------------------------------------------ train tab
    def _build_train_tab(self) -> None:
        self._compact_form = True
        tab = self._make_tab("train")
        tab.columnconfigure(0, weight=0, minsize=S(392))
        tab.columnconfigure(1, weight=1)
        tab.rowconfigure(0, weight=1)

        last_ckpt = self.out_dir / "checkpoints" / "last.pt"
        video_default = self._default_input()
        video_default_text = str(video_default) if video_default.is_file() else ""
        cache_default = self._default_dataset_cache(video_default if video_default.is_file() else None)
        self.train_cfg_var = tk.StringVar(value=str(ROOT / "configs" / "train.yaml"))
        self.train_video_var = tk.StringVar(value=video_default_text)
        self.train_extract_fps_var = tk.StringVar(value="source")
        self.train_max_frames_var = tk.StringVar(value="")
        self.dataset_var = tk.StringVar(value="")  # RAM mode: no frame cache on disk
        self.ckpt_dir_var = tk.StringVar(value=str(self.out_dir / "checkpoints"))
        self.train_mode_var = tk.StringVar(value="hq_inpaint")
        self.epochs_var = tk.StringVar(value="1")
        self.spe_var = tk.StringVar(value="all")
        self.tchunk_var = tk.StringVar(value="4")
        self.batch_var = tk.StringVar(value="1")
        self.train_min_regions_var = tk.StringVar(value="0")
        self.train_max_regions_var = tk.StringVar(value="20")
        self.train_thresh_var = tk.StringVar(value="0.14")
        self.train_thr_fixed_var = tk.BooleanVar(value=False)
        self.train_max_width_var = tk.StringVar(value="0")
        self.train_lookahead_var = tk.StringVar(value="2")
        self.train_mask_only_var = tk.BooleanVar(value=False)
        self.train_source_type_var = tk.StringVar(value="clean")
        self.train_info_var = tk.StringVar(value="last: params=-, steps=-, epoch=- | best: params=-, steps=-, epoch=-")
        try:
            self.master.after(1000, self._refresh_train_info)
        except Exception:
            pass
        self.lr_var = tk.StringVar(value="0.0002")
        self.tprec_var = tk.StringVar(value="fp32")
        self.resume_var = tk.StringVar(value="auto" if last_ckpt.is_file() else "")
        self.train_export_masks_var = tk.BooleanVar(value=False)
        self.train_export_dir_var = tk.StringVar(value=str(self.out_dir / "mask_exports" / "train"))
        self.train_export_stride_var = tk.StringVar(value="1")

        outer, inner = self._form_card(tab, "Training Setup", "Video → spherical frames")
        outer.grid(row=0, column=0, sticky="nsew", padx=(0, S(12)))
        inner.columnconfigure(1, weight=1)

        r = 1
        self._fields2(
            inner, r, "Config / Resume",
            lambda f: PrefixedEntry(f, "YAML", self.train_cfg_var, bg=SURFACE, width=10),
            lambda f: PrefixedEntry(f, "CKPT", self.resume_var, bg=SURFACE, width=10),
        ); r += 1
        self._entry_row(
            inner, r, "Input video", self.train_video_var, browse="open",
            filetypes=[("Video", "*.mp4 *.mov *.mkv *.webm *.m4v"), ("All files", "*.*")],
        ); r += 1
        self._fields2(
            inner, r, "Extract FPS / Max frames",
            lambda f: PrefixedEntry(f, "FPS", self.train_extract_fps_var, bg=SURFACE, width=3),
            lambda f: PrefixedEntry(f, "MAX", self.train_max_frames_var, bg=SURFACE, width=3),
        ); r += 1
        self._entry_row(inner, r, "Checkpoint dir", self.ckpt_dir_var, browse="dir"); r += 1

        # Model cố định: hq_inpaint

        self._fields2(
            inner, r, "Epochs / Steps",
            lambda f: PrefixedEntry(f, "EP", self.epochs_var, bg=SURFACE, width=3),
            lambda f: PrefixedEntry(f, "STEP", self.spe_var, bg=SURFACE, width=3),
        ); r += 1
        self._fields2(
            inner, r, "Chunk / Batch",
            lambda f: PrefixedEntry(f, "CH", self.tchunk_var, bg=SURFACE, width=3),
            lambda f: PrefixedEntry(f, "B", self.batch_var, bg=SURFACE, width=3),
        ); r += 1
        self._fields2(
            inner, r, "Max width / Lookahead",
            lambda f: PrefixedEntry(f, "W", self.train_max_width_var, bg=SURFACE, width=4),
            lambda f: PrefixedEntry(f, "K", self.train_lookahead_var, bg=SURFACE, width=3),
        ); r += 1
        self._form_label(inner, r, "Source clean/censored")
        cb = self._combo(inner, self.train_source_type_var, ["clean", "censored"])
        cb.grid(row=r, column=1, columnspan=2, sticky="ew", pady=S(1 if getattr(self, "_compact_form", False) else 4))
        r += 1
        self._fields2(
            inner, r, "Mosaic regions",
            lambda f: PrefixedEntry(f, "MIN", self.train_min_regions_var, bg=SURFACE, width=3),
            lambda f: PrefixedEntry(f, "MAX", self.train_max_regions_var, bg=SURFACE, width=3),
        ); r += 1
        self._fields2(
            inner, r, "Mask threshold",
            lambda f: PrefixedEntry(f, "THR", self.train_thresh_var, bg=SURFACE, width=4),
            lambda f: CheckBox(f, "Fixed THR", self.train_thr_fixed_var, bg=SURFACE),
        ); r += 1
        self._fields2(
            inner, r, "LR / Precision",
            lambda f: PrefixedEntry(f, "LR", self.lr_var, bg=SURFACE, width=5),
            lambda f: self._combo(f, self.tprec_var, ["fp32", "bf16", "fp16", "auto"]),
        ); r += 1

        # Export (compact): one row to keep train tab within 1366x768 self-test budget.
        er = tk.Frame(inner, bg=SURFACE)
        er.grid(row=r, column=0, columnspan=3, sticky="ew", pady=(S(2), 0))
        CheckBox(er, "Export mask/frame", self.train_export_masks_var, bg=SURFACE).pack(side="left")
        tk.Label(er, text="every", bg=SURFACE, fg=FG_SOFT, font=F_SMALL).pack(side="left", padx=(S(8), S(2)))
        tk.Entry(er, textvariable=self.train_export_stride_var, width=3, bg=SURFACE_2, fg=FG,
                 insertbackground=FG, relief="flat", highlightthickness=1,
                 highlightbackground=BORDER, highlightcolor=ACCENT, font=F_BODY).pack(side="left")
        tk.Label(er, text="dir", bg=SURFACE, fg=FG_SOFT, font=F_SMALL).pack(side="left", padx=(S(8), S(2)))
        de = self._entry(er, self.train_export_dir_var)
        de.pack(side="left", fill="x", expand=True)
        make_button(er, "…", lambda: self._browse(self.train_export_dir_var, "Export dir", "dir"), kind="browse").pack(side="left", padx=(S(4), 0))
        r += 1
        self.train_device = DeviceBanner(inner)
        self.train_device.grid(row=r, column=0, columnspan=3, sticky="ew", pady=(S(0), S(0)))
        r += 1

        btn_row = tk.Frame(inner, bg=SURFACE)
        btn_row.grid(row=r, column=0, columnspan=3, sticky="ew", pady=(S(2), 0))
        btn_row.columnconfigure(0, weight=1)
        self.btn_start_train = make_button(btn_row, "Start Training", self.start_train, kind="primary")
        self.btn_start_train.grid(row=0, column=0, sticky="ew", padx=(0, S(6)))
        self.btn_train_cancel = make_button(btn_row, "Stop", self.cancel_run, kind="danger")
        self.btn_train_cancel.grid(row=0, column=1, sticky="e")
        set_btn_enabled(self.btn_train_cancel, False)
        r += 1


        # ---- right column
        right = tk.Frame(tab, bg=BG)
        right.grid(row=0, column=1, sticky="nsew")
        right.columnconfigure(0, weight=1)
        right.rowconfigure(0, weight=1)

        met_outer, met_inner = card(right, padx=14, pady=10)
        met_outer.grid(row=0, column=0, sticky="nsew")
        mhead, self.train_best_label = section_header(met_inner, "Training Telemetry", right="Best checkpoint: —", bg=SURFACE)
        mhead.pack(fill="x")
        tiles = tk.Frame(met_inner, bg=SURFACE)
        tiles.pack(fill="x", pady=(S(9), 0))
        self.train_tiles: dict[str, MetricTile] = {}
        for key, caption, accent in (
            ("progress", "Epoch / Step", FG), ("loss", "Train Loss", ACCENT_HI),
            ("psnr", "Val PSNR", OK), ("ssim", "Val SSIM", "#a78bfa"),
            ("f1", "Mask F1", WARN),
        ):
            tile = MetricTile(tiles, caption, accent=accent)
            tile.pack(side="left", fill="both", expand=True, padx=(0 if key == "progress" else S(4), 0 if key == "f1" else S(4)))
            self.train_tiles[key] = tile
        self.train_val_line = tk.Label(
            met_inner, text="No training run yet — configure the dataset and start training.",
            bg=SURFACE, fg=MUTED, font=F_SMALL, anchor="w", justify="left",
        )
        self.train_val_line.pack(fill="x", pady=(S(8), 0))
        self._train_val_spacer = tk.Frame(met_inner, bg=SURFACE)
        self._train_val_spacer.pack(fill="both", expand=True)

        prog_outer, prog_inner = card(right, padx=14, pady=10)
        prog_outer.grid(row=1, column=0, sticky="ew", pady=(S(10), 0))
        phead, self.train_phase_label = section_header(prog_inner, "Training Progress", right="Idle", bg=SURFACE)
        phead.pack(fill="x")
        self.train_progress = RoundedProgress(prog_inner, bg=SURFACE, height=10)
        self.train_progress.pack(fill="x", pady=(S(8), S(8)))
        chips = tk.Frame(prog_inner, bg=SURFACE)
        chips.pack(fill="x")
        self.train_chips: dict[str, StatChip] = {}
        for key, caption, accent in (
            ("step", "Step", ACCENT_HI), ("speed", "Steps / s", OK),
            ("eta", "ETA", WARN), ("mode", "Mode", FG),
        ):
            chip = StatChip(chips, caption, "—", accent=accent)
            chip.pack(side="left", fill="x", expand=True, padx=(0 if key == "step" else S(4), 0 if key == "mode" else S(4)))
            self.train_chips[key] = chip

        self._log_card(right, "train").grid(row=2, column=0, sticky="ew", pady=(S(10), 0))

        info_outer, info_inner = card(right, padx=14, pady=10)
        info_outer.grid(row=3, column=0, sticky="ew", pady=(S(10), 0))
        ihead, _ = section_header(info_inner, "One Checkpoint · Three Spherical Stages", right="S² native", bg=SURFACE)
        ihead.pack(fill="x")
        stages = tk.Frame(info_inner, bg=SURFACE)
        stages.pack(fill="x", pady=(S(8), 0))
        for i, (num, title, desc, color) in enumerate((
            ("01", "Mask head", "Detect mosaic regions on the sphere", "#60a5fa"),
            ("02", "Full-eye restorer", "Temporal gating + FFT detail refiner", "#a78bfa"),
            ("03", "Patch ROI", "Tangent restore, feather + seam blend", "#34d399"),
        )):
            stages.columnconfigure(i, weight=1, uniform="stg")
            box = tk.Frame(stages, bg=SURFACE_3, highlightbackground=BORDER, highlightthickness=1)
            box.grid(row=0, column=i, sticky="nsew", padx=(0 if i == 0 else S(4), 0 if i == 2 else S(4)))
            top = tk.Frame(box, bg=SURFACE_3)
            top.pack(fill="x", padx=S(9), pady=(S(7), S(2)))
            tk.Label(top, text=num, bg=SURFACE_3, fg=color, font=F_MONO_B).pack(side="left", padx=(0, S(7)))
            tk.Label(top, text=title, bg=SURFACE_3, fg=FG, font=font(11, "bold")).pack(side="left")
            tk.Label(box, text=desc, bg=SURFACE_3, fg=MUTED, font=F_TINY, anchor="w", justify="left", wraplength=S(230)).pack(fill="x", padx=S(9), pady=(0, S(7)))

    # ------------------------------------------------------------------ inspector tab
        self._compact_form = False

    def _build_inspector_tab(self) -> None:
        from adapters import list_adapters

        tab = self._make_tab("inspect")
        tab.columnconfigure(0, weight=0, minsize=S(360))
        tab.columnconfigure(1, weight=1)
        tab.rowconfigure(0, weight=1)

        self.inspect_fmt_var = tk.StringVar(value="180-sbs-eqr")
        self.inspect_marker: tuple[float, float] | None = None
        self._insp_photo: ImageTk.PhotoImage | None = None
        self._insp_rect: tuple[int, int, int, int] = (0, 0, 1, 1)
        self._insp_scale = 1.0
        self._insp_after: str | None = None
        self._inspect_adapter = None

        outer, inner = self._form_card(tab, "Projection Inspector", "S² mapping")
        outer.grid(row=0, column=0, sticky="nsew", padx=(0, S(12)))
        inner.columnconfigure(1, weight=1)

        r = 1
        self._form_label(inner, r, "Format")
        combo = self._combo(inner, self.inspect_fmt_var, list_adapters())
        combo.grid(row=r, column=1, columnspan=2, sticky="ew", pady=S(4))
        r += 1

        self.inspect_spec_label = tk.Label(
            inner, text="", bg=SURFACE_3, fg=FG_SOFT, font=F_MONO, anchor="w", justify="left",
            padx=S(10), pady=S(8), highlightbackground=BORDER, highlightthickness=1,
        )
        self.inspect_spec_label.grid(row=r, column=0, columnspan=3, sticky="ew", pady=(S(4), S(8)))
        r += 1

        readout = tk.Frame(inner, bg=FIELD, highlightbackground=BORDER, highlightthickness=1)
        readout.grid(row=r, column=0, columnspan=3, sticky="ew")
        readout.columnconfigure(1, weight=1)
        self.inspect_vars: dict[str, tk.StringVar] = {}
        rows = (
            ("direction", "Direction d", "—"),
            ("angles", "Lon θ / Lat φ", "—"),
            ("pixel", "Eye pixel (x, y)", "—"),
            ("domain", "Valid domain", "—"),
            ("margin", "Sphere edge margin", "—"),
            ("seam", "Seam weight", "—"),
        )
        for i, (key, caption, default) in enumerate(rows):
            tk.Label(readout, text=caption.upper(), bg=FIELD, fg=FAINT, font=F_TINY_B, anchor="w").grid(
                row=i, column=0, sticky="w", padx=(S(10), S(8)), pady=S(5)
            )
            var = tk.StringVar(value=default)
            value_kwargs = dict(bg=FIELD, fg=FG if key not in ("domain", "seam") else ACCENT_HI, font=F_MONO_B if key == "direction" else F_MONO, anchor="w")
            lbl = tk.Label(readout, textvariable=var, **value_kwargs)
            lbl.grid(row=i, column=1, sticky="ew", padx=(0, S(10)), pady=S(5))
            self.inspect_vars[key] = var
            if key == "domain":
                self._inspect_domain_label = lbl
        r += 1

        heat_frame = tk.Frame(inner, bg=SURFACE)
        heat_frame.grid(row=r, column=0, columnspan=3, sticky="ew", pady=(S(12), S(4)))
        tk.Label(heat_frame, text="SEAM WEIGHT MAP", bg=SURFACE, fg=FAINT, font=F_TINY_B).pack(anchor="w")
        heat_bar = tk.Canvas(heat_frame, height=S(10), bg=FIELD, highlightthickness=1, highlightbackground=BORDER, bd=0)
        heat_bar.pack(fill="x", pady=(S(5), S(3)))
        colors = ["#132a4a", "#1d4f7a", "#2a8ca0", "#7acb86", "#f3c56b", "#f08a4b", "#d94b4b"]
        for i, col in enumerate(colors):
            heat_bar.create_rectangle(0, 0, S(20), S(12), fill=col, outline="")
            heat_bar.create_rectangle(i * S(24), 0, (i + 1) * S(24), S(12), fill=col, outline="")
        heat_bar.bind("<Configure>", lambda e, c=heat_bar, cols=colors: self._draw_heat_bar(c, cols))
        tk.Label(heat_frame, text="1.0  low near domain interior  →  high near spherical seams  3.0", bg=SURFACE, fg=FAINT, font=F_TINY).pack(anchor="w")
        r += 1

        self.btn_inspect_reset = make_button(inner, "Reset Marker", self._reset_inspector, kind="secondary")
        self.btn_inspect_reset.grid(row=r, column=0, columnspan=3, sticky="ew", pady=(S(12), S(6)))
        r += 1

        tk.Label(
            inner,
            text="Click inside the sphere to inspect d ∈ S², spherical angles, domain validity, edge margin, seam weight and source pixel. Gold lines = lon 0° / lat 0°; 30° grid.",
            bg=SURFACE, fg=MUTED, font=F_SMALL, anchor="w", justify="left", wraplength=S(315),
        ).grid(row=r, column=0, columnspan=3, sticky="ew", pady=(S(2), 0))

        # ---- right canvas
        outer2, inner2 = card(tab, padx=12, pady=10)
        outer2.grid(row=0, column=1, sticky="nsew")
        inner2.columnconfigure(0, weight=1)
        inner2.rowconfigure(1, weight=1)
        head, _ = section_header(inner2, "Spherical Domain & Seam Weight", right="30° graticule", bg=SURFACE)
        head.grid(row=0, column=0, sticky="ew")
        self.inspect_canvas = tk.Canvas(inner2, bg="#070b10", highlightbackground=BORDER, highlightthickness=1, bd=0, cursor="crosshair")
        self.inspect_canvas.grid(row=1, column=0, sticky="nsew", pady=(S(8), 0))
        self.inspect_canvas.bind("<Configure>", lambda _e: self._schedule_inspector())
        self.inspect_canvas.bind("<Button-1>", self._inspector_click)
        self.inspect_fmt_var.trace_add("write", lambda *_: self._on_inspect_format())
        self._on_inspect_format()
        self._reset_inspector(redraw=False)

    def _draw_heat_bar(self, canvas: tk.Canvas, colors: list[str]) -> None:
        canvas.delete("all")
        w = max(S(10), canvas.winfo_width())
        h = max(S(12), canvas.winfo_height())
        n = len(colors)
        for i, col in enumerate(colors):
            canvas.create_rectangle(int(i * w / n), 0, int((i + 1) * w / n) + S(1), h, fill=col, outline="")

    def _schedule_inspector(self) -> None:
        if self._active_tab != "inspect":
            return
        try:
            if self._insp_after is not None:
                self.master.after_cancel(self._insp_after)
            self._insp_after = self.master.after(30, self._render_inspector)
        except tk.TclError:
            self._insp_after = None

    def _on_inspect_format(self) -> None:
        from adapters import get_adapter

        try:
            adapter = get_adapter(self.inspect_fmt_var.get())
        except Exception:
            return
        self._inspect_adapter = adapter
        spec = adapter.spec
        stereo = "SBS stereo · 2 eyes" if spec.stereo == "sbs" else "Mono · 1 eye"
        wrap = "longitude wraps at ±180°" if spec.wrap_lon else f"longitude ±{spec.lon_fov_deg / 2:.0f}° (no wrap)"
        text = (
            f"{spec.name}\n{stereo} · {spec.projection}\n"
            f"FOV {spec.lon_fov_deg:.0f}° lon × {spec.lat_fov_deg:.0f}° lat\n{wrap}"
        )
        self.inspect_spec_label.configure(text=text)
        self.inspect_marker = None
        self._reset_inspector(redraw=False)
        self._schedule_inspector()

    def _reset_inspector(self, redraw: bool = True) -> None:
        self.inspect_marker = None
        for key, var in getattr(self, "inspect_vars", {}).items():
            var.set("—")
            if key == "domain":
                self._inspect_domain_label.configure(fg=ACCENT_HI)
        if redraw:
            self._render_inspector()

    def _inspector_click(self, event: Any) -> None:
        adapter = self._inspect_adapter
        if adapter is None:
            return
        ix, iy, iw, ih = self._insp_rect
        if not (ix <= event.x <= ix + iw and iy <= event.y <= iy + ih):
            return
        u = (event.x - ix) / max(1, iw)
        v = (event.y - iy) / max(1, ih)
        lon = -adapter.lon_span / 2.0 + u * adapter.lon_span
        lat = adapter.lat_span / 2.0 - v * adapter.lat_span
        self._select_inspector_point(lon, lat)

    def _select_inspector_point(self, lon: float, lat: float) -> None:
        from core.spherical import dirs_from_angles, seam_weight_map

        adapter = self._inspect_adapter
        if adapter is None:
            return
        lon = float(max(-adapter.lon_span / 2.0, min(adapter.lon_span / 2.0, lon)))
        lat = float(max(-adapter.lat_span / 2.0, min(adapter.lat_span / 2.0, lat)))
        self.inspect_marker = (lon, lat)
        lon_e, lat_e = adapter.angles(4, 4)
        eye_w = 4
        # compute from unit direction to stay consistent with adapter.in_domain
        d = dirs_from_angles(lon, lat).astype(np.float64)
        d = d / max(float(np.linalg.norm(d)), 1e-12)
        valid = bool(adapter.in_domain(d.reshape(1, 3))[0])
        sw = float(seam_weight_map(d.reshape(1, 3), adapter)[0])
        lat_edge = max(0.0, adapter.lat_span / 2.0 - abs(lat))
        if adapter.wrap_lon:
            lon_edge = max(0.0, math.pi - abs(lon))
        else:
            lon_edge = max(0.0, adapter.lon_span / 2.0 - abs(lon))
        margin_deg = math.degrees(min(lat_edge, lon_edge))
        # pixel centre coordinates for an arbitrary reference eye size 1920x1920 (shown normalized too)
        eye_h, eye_w_ref = 1920, 1920
        px = (lon / adapter.lon_span + 0.5) * eye_w_ref
        py = (0.5 - lat / adapter.lat_span) * eye_h
        self.inspect_vars["direction"].set(f"({d[0]:+.4f}, {d[1]:+.4f}, {d[2]:+.4f})")
        self.inspect_vars["angles"].set(f"{math.degrees(lon):+7.2f}° / {math.degrees(lat):+7.2f}°")
        self.inspect_vars["pixel"].set(f"({px:7.1f}, {py:7.1f}) @ 1920²")
        self.inspect_vars["domain"].set("VALID" if valid else "OUTSIDE DOMAIN")
        self._inspect_domain_label.configure(fg=OK if valid else ERR)
        self.inspect_vars["margin"].set(f"{margin_deg:5.2f}° to spherical edge")
        self.inspect_vars["seam"].set(f"{sw:.3f}   (1.0 interior → 3.0 seam)")
        self._render_inspector()

    def _inspector_heat(self, adapter: Any, w: int, h: int) -> np.ndarray:
        from core.spherical import seam_weight_map

        w = max(8, min(int(w), S(900)))
        h = max(8, min(int(h), S(620)))
        lon = ((np.arange(w, dtype=np.float64) + 0.5) / w - 0.5) * adapter.lon_span
        lat = (0.5 - (np.arange(h, dtype=np.float64) + 0.5) / h) * adapter.lat_span
        lon_g, lat_g = np.meshgrid(lon, lat)
        cos_lat = np.cos(lat_g)
        dirs = np.stack([cos_lat * np.sin(lon_g), np.sin(lat_g), cos_lat * np.cos(lon_g)], axis=-1)
        sw = seam_weight_map(dirs, adapter)
        t = np.clip((sw - 1.0) / 2.0, 0.0, 1.0)
        stops = np.linspace(0.0, 1.0, 7)
        palette = np.array([
            [19, 42, 74], [29, 79, 122], [42, 140, 160],
            [122, 203, 134], [243, 197, 107], [240, 138, 75], [217, 75, 75],
        ], dtype=np.float32)
        rgb = np.stack([np.interp(t, stops, palette[:, c]) for c in range(3)], axis=-1)
        # subtle vignette to make the sphere feel dimensional
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        u = (xx / max(1, w - 1) - 0.5) * 2.0
        v = (yy / max(1, h - 1) - 0.5) * 2.0
        vig = 1.0 - 0.16 * np.clip(u * u + v * v, 0.0, 1.5)
        rgb = np.clip(rgb * vig[..., None], 0, 255).astype(np.uint8)
        return rgb

    def _render_inspector(self) -> None:
        self._insp_after = None
        adapter = self._inspect_adapter
        canvas = getattr(self, "inspect_canvas", None)
        if adapter is None or canvas is None:
            return
        try:
            w, h = canvas.winfo_width(), canvas.winfo_height()
        except tk.TclError:
            return
        if w < S(80) or h < S(80):
            return
        canvas.delete("all")
        ml, mr, mt, mb = S(50), S(22), S(26), S(40)
        avail_w, avail_h = max(S(20), w - ml - mr), max(S(20), h - mt - mb)
        aspect = adapter.lon_span / adapter.lat_span
        if avail_w / avail_h > aspect:
            ih = avail_h
            iw = int(round(ih * aspect))
        else:
            iw = avail_w
            ih = int(round(iw / aspect))
        ix = ml + (avail_w - iw) // 2
        iy = mt + (avail_h - ih) // 2
        self._insp_rect = (ix, iy, iw, ih)
        heat = self._inspector_heat(adapter, iw, ih)
        img = Image.fromarray(heat, "RGB")
        photo = ImageTk.PhotoImage(img)
        self._insp_photo = photo
        canvas.create_image(ix, iy, anchor="nw", image=photo)
        canvas.create_rectangle(ix, iy, ix + iw, iy + ih, outline="#4f7fb5", width=max(1, S(1)))

        def to_px(lon_rad: float, lat_rad: float) -> tuple[float, float]:
            x = ix + (lon_rad / adapter.lon_span + 0.5) * iw
            y = iy + (0.5 - lat_rad / adapter.lat_span) * ih
            return x, y

        lon_deg_span = adapter.spec.lon_fov_deg
        lat_deg_span = adapter.spec.lat_fov_deg
        lon_ticks = [d for d in range(-180, 181, 30) if -lon_deg_span / 2 - 1e-6 <= d <= lon_deg_span / 2 + 1e-6]
        lat_ticks = [d for d in range(-90, 91, 30) if -lat_deg_span / 2 - 1e-6 <= d <= lat_deg_span / 2 + 1e-6]

        for d in lon_ticks:
            x, _y = to_px(math.radians(d), 0.0)
            major = d == 0
            canvas.create_line(x, iy, x, iy + ih, fill="#ffd27d" if major else "#9fc4ea", width=max(1, S(2 if major else 1)), dash=() if major else (S(3), S(4)))
            canvas.create_text(x, iy + ih + S(13), text=f"{d:+d}°" if d else "0°", fill="#ffd27d" if major else "#8fa6c0", font=F_TINY_B if major else F_TINY)
        for d in lat_ticks:
            _x, y = to_px(0.0, math.radians(d))
            major = d == 0
            canvas.create_line(ix, y, ix + iw, y, fill="#ffd27d" if major else "#9fc4ea", width=max(1, S(2 if major else 1)), dash=() if major else (S(3), S(4)))
            canvas.create_text(ix - S(10), y, text=f"{d:+d}°" if d else "0°", fill="#ffd27d" if major else "#8fa6c0", font=F_TINY_B if major else F_TINY, anchor="e")
        canvas.create_text(ix, iy - S(12), text="LONGITUDE θ  (left → right across spherical FOV)", fill="#8fa6c0", font=F_TINY, anchor="w")
        canvas.create_text(ix - S(10), iy - S(12), text="LAT φ", fill="#8fa6c0", font=F_TINY, anchor="e")
        canvas.create_text(ix + iw - S(4), iy + ih + S(24), text=f"adapter: {adapter.name}", fill="#6f86a2", font=F_MONO, anchor="e")

        if self.inspect_marker is not None:
            lon_m, lat_m = self.inspect_marker
            mx, my = to_px(lon_m, lat_m)
            canvas.create_line(mx - S(16), my, mx + S(16), my, fill="#ffffff", width=max(1, S(1)))
            canvas.create_line(mx, my - S(16), mx, my + S(16), fill="#ffffff", width=max(1, S(1)))
            canvas.create_oval(mx - S(9), my - S(9), mx + S(9), my + S(9), outline="#ffffff", width=max(1, S(2)))
            canvas.create_oval(mx - S(3), my - S(3), mx + S(3), my + S(3), fill="#ffd27d", outline="")
            anchor = "w" if mx < ix + iw * 0.7 else "e"
            dx = S(14) if anchor == "w" else -S(14)
            label_deg_lat = (math.degrees(lat_m) / adapter.lat_span) * adapter.spec.lat_fov_deg
            # degrees directly from spherical angles
            txt = f"θ {math.degrees(lon_m):+.1f}°  φ {math.degrees(lat_m):+.1f}°"
            tx = min(max(mx + dx, ix + S(8)), ix + iw - S(8))
            ty = my - S(18) if my > iy + S(26) else my + S(20)
            tid = canvas.create_text(tx, ty, text=txt, fill="#08101c", font=F_TINY_B, anchor=anchor)
            bbox = canvas.bbox(tid)
            if bbox:
                bg = canvas.create_rectangle(bbox[0] - S(6), bbox[1] - S(3), bbox[2] + S(6), bbox[3] + S(3), fill="#ffd27d", outline="")
                canvas.tag_lower(bg, tid)
            self._insp_degree_label = label_deg_lat

    # ------------------------------------------------------------------ config/helpers
    @staticmethod
    def _opt_float(text: str) -> float | None:
        s = (text or "").strip()
        return float(s) if s else None

    @staticmethod
    def _opt_int(text: str) -> int | None:
        s = (text or "").strip()
        return int(float(s)) if s else None

    @staticmethod
    def _fmt_time(seconds: Any) -> str:
        try:
            s = max(0, int(round(float(seconds))))
        except Exception:
            return "—"
        if s >= 3600:
            return f"{s // 3600:d}:{(s % 3600) // 60:02d}:{s % 60:02d}"
        return f"{s // 60:02d}:{s % 60:02d}"

    def _infer_cfg(self) -> dict[str, Any]:
        min_regions = int(self.infer_min_regions_var.get().strip() or 0)
        max_regions = int(self.infer_regions_var.get().strip() or 20)
        if min_regions < 0 or max_regions < min_regions or max_regions < 1:
            raise ValueError("Regions must satisfy 0 <= min <= max and max >= 1")
        cfg: dict[str, Any] = {
            "format": self.fmt_var.get().strip() or "180-sbs-eqr",
            "chunk_size": int(self.chunk_var.get().strip() or 2),
            "tile_size": int(self.tile_var.get().strip() or 32),
            "mask_threshold": float(self.thr_var.get().strip() or 0.14),
            "mask_threshold_fixed": bool(self.infer_thr_fixed_var.get()),
            "min_regions": min_regions,
            "max_regions": max_regions,
            "precision": self.prec_var.get().strip() or "auto",
            "device": "auto",
            "checkpoint": self.ckpt_var.get().strip(),
            "codec": self.codec_var.get().strip() or "libx264",
            "crf": int(self.crf_var.get().strip() or 18),
            "width": self._opt_int(self.w_var.get()),
            "height": self._opt_int(self.h_var.get()),
            "fps": self._opt_float(self.fps_var.get()),
            "min_region_pixels": 16,
            "mask_mode": self.mask_mode_var.get().strip() or "auto",
            "expected_regions_per_eye": 0,
            "export_masks": bool(getattr(self, "infer_export_masks_var", None).get()) if hasattr(self, "infer_export_masks_var") else False,
            "export_masks_dir": (getattr(self, "infer_export_dir_var", None).get().strip() or None) if hasattr(self, "infer_export_dir_var") else None,
            "export_masks_stride": max(1, int(getattr(self, "infer_export_stride_var", None).get().strip() or 1)) if hasattr(self, "infer_export_stride_var") else 1,
        }
        if bool(self.save_prev_var.get()):
            cfg["save_preview"] = str(self.out_dir / "preview" / "gui_run")
        return cfg

    def _update_infer(self, *_args: Any) -> None:
        """Hook for variable changes (kept for API compatibility)."""

    def _train_overrides(self) -> dict[str, Any]:
        resume = self.resume_var.get().strip()
        min_regions = int(self.train_min_regions_var.get().strip() or 0)
        max_regions = int(self.train_max_regions_var.get().strip() or 20)
        if min_regions < 0 or max_regions < min_regions or max_regions < 1:
            raise ValueError("Mosaic regions must satisfy 0 <= min <= max and max >= 1")
        overrides: dict[str, Any] = {
            "data.root": self.dataset_var.get().strip(),
            "data.chunk_size": int(self.tchunk_var.get().strip() or 4),
            "data.batch_size": int(self.batch_var.get().strip() or 1),
            "generator.min_regions": min_regions,
            "generator.max_regions": max_regions,
            "model.mode": "hq_inpaint",
            "train.epochs": int(self.epochs_var.get().strip() or 1),
            "train.steps_per_epoch": parse_steps_per_epoch(self.spe_var.get()),
            "train.lr": float(self.lr_var.get().strip() or 2e-4),
            "train.precision": self.tprec_var.get().strip() or "fp32",
            "train.mask_threshold": float(self.train_thresh_var.get().strip() or 0.14),
            "train.mask_threshold_fixed": bool(self.train_thr_fixed_var.get()),
            "train.checkpoint_dir": self.ckpt_dir_var.get().strip(),
            "train.resume": resume or None,
            # The installed app dir (/opt/mosaic-restore) is root-owned and
            # read-only for users; never inherit a relative config log path.
            "train.log_file": str(self.log_dir / "train.log"),
        }
        raw_mw = self.train_max_width_var.get().strip()
        if raw_mw:
            overrides["data.max_width"] = int(float(raw_mw))
        raw_lh = self.train_lookahead_var.get().strip()
        if raw_lh:
            overrides["data.lookahead_chunks"] = max(1, int(float(raw_lh)))
        overrides["train.export_masks"] = bool(getattr(self, "train_export_masks_var", None).get()) if hasattr(self, "train_export_masks_var") else False
        overrides["train.export_masks_dir"] = (getattr(self, "train_export_dir_var", None).get().strip() or None) if hasattr(self, "train_export_dir_var") else None
        overrides["train.export_masks_stride"] = max(1, int(getattr(self, "train_export_stride_var", None).get().strip() or 1)) if hasattr(self, "train_export_stride_var") else 1
        source_type = self.train_source_type_var.get().strip() if hasattr(self, 'train_source_type_var') else "clean"
        # 2 modes: clean -> full auto (synthetic mask); censored -> mask-only + heuristic
        if source_type == "censored":
            overrides["train.mask_only"] = True
            overrides["data.source_type"] = "censored"
        else:
            overrides["train.mask_only"] = False
            overrides["data.source_type"] = "clean"
        return overrides

    def _update_train(self, *_args: Any) -> None:
        """Hook for variable changes (kept for API compatibility)."""

    def _launch_worker(self, job: str, target: Any) -> None:
        if self.running:
            return
        self.cancel_event.clear()
        self.running = True
        self._active_job = job
        self._set_running_ui(True, job)
        if job == "infer":
            self.infer_progress.set(0, False)
            self.infer_phase_label.configure(text="Starting…", fg=ACCENT_HI)
            for chip in self.infer_chips.values():
                chip.set("—")
        else:
            self.train_progress.set(0, False)
            self.train_phase_label.configure(text="Starting…", fg=ACCENT_HI)
            for chip in self.train_chips.values():
                chip.set("—")

        def run() -> None:
            try:
                result = target()
                self.queue.put(("done", (job, result)))
            except InterruptedError as exc:
                self.queue.put(("cancelled", (job, str(exc) or "cancelled by user")))
            except Exception as exc:
                msg = f"{type(exc).__name__}: {exc}"
                if "cancel" in str(exc).lower():
                    self.queue.put(("cancelled", (job, msg)))
                else:
                    self.queue.put(("error", (job, msg)))

        self.worker = threading.Thread(target=run, name=f"mosaic-{job}", daemon=True)
        self.worker.start()

    def _set_running_ui(self, running: bool, job: str | None = None) -> None:
        for btn in (self.btn_dry, self.btn_start_infer, self.btn_start_train):
            set_btn_enabled(btn, not running)
        set_btn_enabled(self.btn_cancel, bool(running and job == "infer"))
        set_btn_enabled(self.btn_train_cancel, bool(running and job == "train"))

    # ------------------------------------------------------------------ actions
    def start_infer(self) -> None:
        input_path = self.in_var.get().strip()
        output_path = self.out_var.get().strip()
        try:
            _ = self._infer_cfg()
        except Exception as exc:
            self._show_error("infer", f"Invalid inference parameters: {exc}")
            return
        if not input_path:
            self._show_error("infer", "Input video is required.")
            return
        if not Path(input_path).is_file():
            self._show_error("infer", f"Input video not found: {input_path}")
            return
        if not output_path:
            self._show_error("infer", "Output video path is required.")
            return
        if Path(input_path).resolve() == Path(output_path).resolve():
            self._show_error("infer", "Output path must differ from the input path.")
            return
        if not self.ckpt_var.get().strip() or not Path(self.ckpt_var.get().strip()).is_file():
            self._show_error("infer", f"Checkpoint not found: {self.ckpt_var.get().strip() or '(empty)'}")
            return
        cfg = self._infer_cfg()
        strict = bool(self.strict_var.get())
        self._last_infer_preview = None
        self._infer_log_lines = []
        self.infer_log.configure(text="Starting inference…")

        def target() -> dict[str, Any]:
            from core.pipeline import run_inference

            return run_inference(
                input_path, output_path, cfg, strict_format=strict,
                progress_cb=lambda p: self.queue.put(("progress", ("infer", p))),
                cancel_event=self.cancel_event,
            )

        self._write_log(f"infer start: {Path(input_path).name} → {Path(output_path).name} format={cfg['format']} precision={cfg['precision']}")
        self._launch_worker("infer", target)

    def dry_run_infer(self) -> None:
        input_path = self.in_var.get().strip()
        if not input_path or not Path(input_path).is_file():
            self._show_error("infer", f"Input video not found: {input_path or '(empty)'}")
            return
        try:
            cfg = self._infer_cfg()
        except Exception as exc:
            self._show_error("infer", f"Invalid inference parameters: {exc}")
            return
        strict = bool(self.strict_var.get())
        self._last_infer_preview = None
        self._infer_log_lines = []
        self.infer_log.configure(text="Probing video and validating checkpoint…")

        def target() -> dict[str, Any]:
            from core.pipeline import run_inference

            return run_inference(
                input_path, None, cfg, dry_run=True, strict_format=strict,
                progress_cb=lambda p: self.queue.put(("progress", ("infer", p))),
            )

        self._write_log(f"infer dry-run: {Path(input_path).name} format={cfg['format']}")
        self._launch_worker("infer", target)

    def _refresh_train_info(self, extra: str = "") -> None:
        def _read_ck(p: Path):
            import torch
            try:
                ck = torch.load(p, map_location="cpu", weights_only=False)
            except TypeError:
                ck = torch.load(p, map_location="cpu")
            params = ck.get("parameters") or 0
            gs = ck.get("global_step") or ck.get("step") or 0
            ep = ck.get("epoch") or 0
            hist = ck.get("history") or []
            if hist and isinstance(hist, list) and hist:
                last = hist[-1] if isinstance(hist[-1], dict) else {}
                gs = gs or last.get("global_step") or last.get("step") or 0
                ep = ep or last.get("epoch") or 0
            if not params:
                sd = ck.get("model") or ck.get("model_state_dict") or {}
                if isinstance(sd, dict):
                    try:
                        params = sum(int(v.numel()) for v in sd.values() if hasattr(v, "numel"))
                    except Exception:
                        params = 0
            best = ck.get("best_metrics") or ck.get("metrics") or {}
            psnr = best.get("psnr")
            return int(params), int(gs), int(ep), psnr

        ckdir = self.ckpt_dir_var.get().strip() if hasattr(self, "ckpt_dir_var") else ""
        base = Path(ckdir or (getattr(self, "out_dir", Path(".")) / "checkpoints"))
        last_p = base / "last.pt"
        best_p = base / "best.pt"
        self._train_steps_before = 0
        parts = []
        try:
            if last_p.is_file():
                params, gs, ep, psnr = _read_ck(last_p)
                self._train_steps_before = gs
                ptxt = f"params={params:,}" if params else "params=-"
                s = f"last: {ptxt}, steps={gs:,}, epoch={ep}"
                if isinstance(psnr, (int, float)):
                    s += f", psnr={psnr:.2f}"
                parts.append(s)
            if best_p.is_file():
                params, gs, ep, psnr = _read_ck(best_p)
                ptxt = f"params={params:,}" if params else "params=-"
                s = f"best: {ptxt}, steps={gs:,}, epoch={ep}"
                if isinstance(psnr, (int, float)):
                    s += f", psnr={psnr:.2f}"
                parts.append(s)
        except Exception:
            pass
        info = " | ".join(parts) if parts else "Checkpoint: (chưa có) | params: - | steps: - | epoch: -"
        if extra:
            info = info + " | " + extra
        if hasattr(self, "train_info_var"):
            self.train_info_var.set(info)

    def start_train(self) -> None:
        self._refresh_train_info()
        cfg_path = self.train_cfg_var.get().strip()
        if not cfg_path or not Path(cfg_path).is_file():
            self._show_error("train", f"Training config not found: {cfg_path or '(empty)'}")
            return
        video = self.train_video_var.get().strip()
        dataset = self.dataset_var.get().strip()
        if video:
            if not Path(video).is_file():
                self._show_error("train", f"Training video not found: {video}")
                return
            # RAM mode: no frame cache on disk. Keep only tiny metadata.
            if not dataset:
                dataset = str(self.out_dir / "ram_datasets" / Path(video).stem)
                self.dataset_var.set(dataset)
        elif not dataset or not Path(dataset).is_dir():
            self._show_error("train", f"Dataset not found: {dataset or '(empty)'}")
            return
        ckpt_dir = self.ckpt_dir_var.get().strip()
        if not ckpt_dir:
            self._show_error("train", "Checkpoint directory is required.")
            return
        try:
            overrides = self._train_overrides()
        except Exception as exc:
            self._show_error("train", f"Invalid training parameters: {exc}")
            return
        extract_fps: float | None = None
        max_frames: int | None = None
        if video:
            try:
                extract_fps = parse_extract_fps(self.train_extract_fps_var.get())
                raw_max = self.train_max_frames_var.get().strip()
                if raw_max:
                    max_frames = int(float(raw_max))
                    if max_frames <= 0:
                        raise ValueError("Max frames must be positive")
            except Exception as exc:
                self._show_error("train", f"Invalid extraction parameters: {exc}")
                return
        self._train_log_lines = []
        self.train_log.configure(text="Preparing RAM video stream…" if video else "Preparing trainer…")

        def cb(p: dict[str, Any]) -> None:
            if self.cancel_event.is_set():
                raise InterruptedError("training cancelled by user")
            self.queue.put(("progress", ("train", p)))

        def target() -> dict[str, Any]:
            from adapters import get_adapter
            from core.trainer import load_train_config, train_from_config
            from core.video_dataset import extract_video_to_dataset

            run_overrides = dict(overrides)
            extraction: dict[str, Any] | None = None
            if video:
                cfg_peek = load_train_config(cfg_path, run_overrides)
                adapter = get_adapter(str(cfg_peek.get("adapter", "180-sbs-eqr")))
                chunk_size = 4
                raw_chunk = (overrides or {}).get("data.chunk_size")
                if raw_chunk is not None:
                    chunk_size = int(raw_chunk)
                extraction = extract_video_to_dataset(
                    video,
                    dataset,
                    adapter,
                    extract_fps=extract_fps,
                    max_frames=max_frames,
                    reuse=True,
                    progress_cb=cb,
                    cancel_event=self.cancel_event,
                    chunk_size=chunk_size,
                    write_frames=False,
                )
                run_overrides["data.root"] = str(extraction["output"])
                total = extraction.get("total_frames") or extraction.get("frames") or 0
                self.queue.put(("progress", ("train", {
                    "stage": "log",
                    "line": f"RAM mode ready · {total} frames indexed ({extraction['width']}×{extraction['height']} @ {extraction['fps']:g} fps), no disk frame cache",
                })))
            result = train_from_config(cfg_path, run_overrides, progress_cb=cb)
            if extraction is not None:
                result["video_extraction"] = extraction
                result["dataset_root"] = extraction["output"]
            return result

        if video:
            self._write_log(
                f"train start: config={Path(cfg_path).name} video={Path(video).name} "
                f"ram_mode=true fps={('source' if extract_fps is None else f'{extract_fps:g}')} "
                f"max={max_frames or 'all'} mode={overrides.get('model.mode')}"
            )
        else:
            self._write_log(f"train start: config={Path(cfg_path).name} dataset={dataset} mode={overrides.get('model.mode')}")
        self._launch_worker("train", target)

    def cancel_run(self) -> None:
        if not self.running:
            return
        self.cancel_event.set()
        job = self._active_job or "infer"
        if job == "infer":
            self.infer_phase_label.configure(text="Cancelling after current chunk…", fg=WARN)
            self._set_log2("infer", "Cancel requested — stopping after current chunk")
        else:
            self.train_phase_label.configure(text="Cancelling after current step…", fg=WARN)
            self._set_log2("train", "Cancel requested — stopping after current step")

    def _show_error(self, which: str, msg: str) -> None:
        self._write_log(f"{which} error: {msg}")
        self._set_log2(which, f"Error: {msg}")
        if which == "infer":
            self.infer_phase_label.configure(text="Error", fg=ERR)
        else:
            self.train_phase_label.configure(text="Error", fg=ERR)

    # ------------------------------------------------------------------ queue
    def _drain_queue(self) -> None:
        try:
            for _ in range(80):
                kind, payload = self.queue.get_nowait()
                if kind == "env":
                    rep, di = payload
                    self._apply_env(rep, di)
                elif kind == "env_error":
                    self._apply_env_error(payload)
                elif kind == "progress":
                    job, p = payload
                    self._handle_progress(job, p)
                elif kind == "done":
                    job, result = payload
                    self._handle_done(job, result)
                elif kind == "cancelled":
                    job, msg = payload
                    self._handle_cancelled(job, msg)
                elif kind == "error":
                    job, msg = payload
                    self._handle_error(job, msg)
        except queue.Empty:
            pass
        except Exception:
            traceback.print_exc()
        try:
            if self.master.winfo_exists():
                self.master.after(40, self._drain_queue)
        except tk.TclError:
            pass

    def _handle_progress(self, job: str, p: dict[str, Any]) -> None:
        stage = p.get("stage", "")
        if job == "infer":
            if stage == "dry-run":
                plan = p.get("plan") or {}
                total = int(p.get("total") or 0)
                est = plan.get("estimated_chunks")
                self.infer_progress.set(0, False)
                self.infer_phase_label.configure(text="Plan ready", fg=OK)
                self.infer_chips["frames"].set(f"0 / {total or '?'}")
                self.infer_chips["speed"].set("—")
                self.infer_chips["eta"].set("—")
                self.infer_chips["chunks"].set(f"{est if est is not None else '—'} est.")
                target = plan.get("target") or {}
                src = plan.get("source") or {}
                txt = (
                    f"Dry run OK · {src.get('width')}×{src.get('height')} @ {float(src.get('fps') or 0):.2f} fps · "
                    f"{total} frames · {est} chunks · {plan.get('precision')} on {plan.get('device')}"
                )
                self._set_log2("infer", txt)
                return
            done = int(p.get("done") or 0)
            total = int(p.get("total") or 0)
            pct = (100.0 * done / total) if total > 0 else (100.0 if stage == "done" else 0.0)
            finished = stage == "done"
            self.infer_progress.set(pct, done=finished)
            fps = float(p.get("fps") or 0.0)
            eta = p.get("eta") or 0.0
            elapsed = float(p.get("elapsed") or 0.0)
            chunks = int(p.get("chunks") or 0)
            oom = p.get("oom_reductions") or []
            self.infer_phase_label.configure(
                text=("Completed" if finished else ("Restoring…" if chunks else "Preparing…")),
                fg=OK if finished else ACCENT_HI,
            )
            self.infer_chips["frames"].set(f"{done} / {total or '?'}")
            self.infer_chips["speed"].set(f"{fps:.2f} fps")
            self.infer_chips["eta"].set("00:00" if finished else self._fmt_time(eta))
            suffix = f" · OOM×{len(oom)}" if oom else ""
            self.infer_chips["chunks"].set(f"{chunks}{suffix}")
            if p.get("preview"):
                self._last_infer_preview = p["preview"]
                if not hasattr(self, "show_preview_var") or self.show_preview_var.get():
                    self.preview.update_preview(p["preview"])
            msg = str(p.get("message") or "")
            if msg and hasattr(self, "infer_regions_info_var"):
                if "per_eye=" in msg:
                    self.infer_regions_info_var.set("Mosaic regions " + msg[msg.find("per_eye="):])
                else:
                    self.infer_regions_info_var.set("Mosaic regions " + msg)
            if not finished and chunks:
                line = f"Chunk {chunks} · {done}/{total or '?'} frames · {fps:.2f} fps · elapsed {self._fmt_time(elapsed)}{suffix}"
                if msg:
                    line += " | " + msg
                self._set_log2("infer", line)
        else:
            if stage == "extract":
                done = int(p.get("done") or 0)
                total = int(p.get("total") or 0)
                pct = float(p.get("pct") or 0.0)
                reused = bool(p.get("reused"))
                finished = bool(p.get("done_extract")) or reused
                self.train_progress.set(min(100.0, max(0.0, pct)), done=bool(finished and p.get("done_extract")))
                self.train_phase_label.configure(
                    text=("Frames cached" if reused else ("Frames ready" if p.get("done_extract") else "Extracting frames…")),
                    fg=OK if (reused or p.get("done_extract")) else ACCENT_HI,
                )
                self.train_chips["step"].set(f"{done} / {total or '?'}")
                self.train_chips["speed"].set(f"{float(p.get('fps') or 0.0):.1f} fps")
                self.train_chips["eta"].set(self._fmt_time(p.get("eta") or 0.0))
                self.train_chips["mode"].set("video → PNG")
                if p.get("line"):
                    self._set_log2("train", str(p["line"]))
                return
            if stage == "log":
                self._set_log2("train", str(p.get("line") or ""))
                return
            if stage == "train":
                step = int(p.get("step") or 0)
                total_steps = int(p.get("total_steps") or 0)
                pct = (100.0 * step / total_steps) if total_steps > 0 else 0.0
                self.train_progress.set(pct, False)
                self.train_phase_label.configure(text=f"Training · epoch {p.get('epoch')}/{p.get('epochs')}", fg=ACCENT_HI)
                self.train_tiles["progress"].set(f"{p.get('epoch')}/{p.get('epochs')} · {step}")
                self.train_tiles["loss"].set(f"{float(p.get('loss') or 0.0):.4f}")
                self.train_chips["step"].set(f"{step} / {total_steps}")
                self.train_chips["speed"].set(f"{float(p.get('fps') or 0.0):.2f}")
                self.train_chips["eta"].set(self._fmt_time(p.get("eta") or 0.0))
                self.train_chips["mode"].set(self.train_mode_var.get())
                if p.get("line"):
                    self._set_log2("train", str(p["line"]))
                return
            if stage == "val":
                metrics = p.get("metrics") or {}
                self._apply_train_metrics(metrics)
                return
            if stage == "epoch":
                self.train_phase_label.configure(text=f"Epoch {p.get('epoch')}/{p.get('epochs')} finished", fg=ACCENT_HI)
                if p.get("line"):
                    self._set_log2("train", str(p["line"]))

    def _apply_train_metrics(self, metrics: dict[str, Any], *, best: bool = False) -> None:
        if not metrics:
            return
        if "psnr" in metrics:
            self.train_tiles["psnr"].set(f"{float(metrics['psnr']):.2f} dB")
        if "ssim" in metrics:
            self.train_tiles["ssim"].set(f"{float(metrics['ssim']):.4f}")
        if "mask_f1" in metrics:
            self.train_tiles["f1"].set(f"{float(metrics['mask_f1']):.4f}")
        if "seam_error" in metrics:
            self.train_tiles["loss"].set(f"{float(metrics.get('total', metrics.get('charbonnier', 0.0))):.4f}")
        bits = []
        for label, key, fmt in (("PSNR", "psnr", "{:.2f} dB"), ("SSIM", "ssim", "{:.4f}"), ("Mask F1", "mask_f1", "{:.4f}"), ("Seam", "seam_error", "{:.4f}")):
            if key in metrics:
                try:
                    bits.append(f"{label} {fmt.format(float(metrics[key]))}")
                except Exception:
                    pass
        if bits:
            prefix = "Best validation" if best else "Latest validation"
            self.train_val_line.configure(text=f"{prefix}: " + " · ".join(bits))

    def _handle_done(self, job: str, result: dict[str, Any]) -> None:
        self.running = False
        self._active_job = None
        self._set_running_ui(False)
        if job == "infer":
            res = result or {}
            if res.get("dry_run"):
                self.infer_phase_label.configure(text="Plan ready", fg=OK)
                self._write_log("infer dry-run complete")
                return
            frames = int(res.get("frames_written") or 0)
            elapsed = float(res.get("elapsed") or 0.0)
            fps = float(res.get("fps_processed") or 0.0)
            chunks = int(res.get("chunks") or 0)
            self.infer_progress.set(100.0, done=True)
            self.infer_phase_label.configure(text="Completed", fg=OK)
            self.infer_chips["frames"].set(f"{frames} / {frames}")
            self.infer_chips["speed"].set(f"{fps:.2f} fps")
            self.infer_chips["eta"].set("00:00")
            self.infer_chips["chunks"].set(str(chunks))
            oom = res.get("oom_reductions") or []
            line = f"Done · {frames} frames · {elapsed:.2f}s · {fps:.2f} fps → {Path(str(res.get('output') or self.out_var.get())).name}"
            if oom:
                line += f" · OOM reductions: {', '.join(map(str, oom))}"
            self._set_log2("infer", line)
            self.master.after(120, self._refresh_vram)
        else:
            res = result or {}
            best_metrics = res.get("best_metrics") or {}
            self._apply_train_metrics(best_metrics, best=True)
            self.train_progress.set(100.0, done=True)
            self.train_phase_label.configure(text="Completed", fg=OK)
            step = int(res.get("global_step") or 0)
            self.train_tiles["progress"].set(f"{res.get('epochs', '—')} ep · {step} st")
            self.train_chips["step"].set(str(step))
            self.train_chips["speed"].set("—")
            self.train_chips["eta"].set("00:00")
            self.train_chips["mode"].set(str(res.get("precision") or self.tprec_var.get()))
            best_ckpt = res.get("best_checkpoint") or res.get("last_checkpoint")
            if best_ckpt:
                self.train_best_label.configure(text=f"Best checkpoint: {Path(str(best_ckpt)).name}")
            params_n = int(res.get('parameters') or 0)
            before = int(getattr(self, '_train_steps_before', 0) or 0)
            added = max(0, step - before)
            line = (
                f"Training complete · params {params_n:,} · +{added} steps (tổng {step}) · "
                f"{res.get('device')} {res.get('precision')} → {Path(str(res.get('last_checkpoint') or self.ckpt_dir_var.get())).name}"
            )
            self._set_log2("train", line)
            self._refresh_train_info(extra=f"+{added} step, tổng {step}")
            log_fields = ("global_step", "epochs", "best_checkpoint", "last_checkpoint", "parameters", "device", "precision", "dataset_root")
            self._write_log("train complete: " + json.dumps({k: res.get(k) for k in log_fields if k in res}, ensure_ascii=False, default=str))
            self.master.after(120, self._refresh_vram)

    def _handle_cancelled(self, job: str, msg: str) -> None:
        self.running = False
        self._active_job = None
        self._set_running_ui(False)
        if job == "infer":
            self.infer_phase_label.configure(text="Cancelled", fg=WARN)
            self._set_log2("infer", f"Cancelled: {msg}")
        else:
            self.train_phase_label.configure(text="Cancelled", fg=WARN)
            self._set_log2("train", f"Cancelled: {msg}")
        self._write_log(f"{job} cancelled: {msg}")

    def _handle_error(self, job: str, msg: str) -> None:
        self.running = False
        self._active_job = None
        self._set_running_ui(False)
        if job == "infer":
            self.infer_phase_label.configure(text="Failed", fg=ERR)
        else:
            self.train_phase_label.configure(text="Failed", fg=ERR)
        self._set_log2(job, f"Error: {msg}")
        self._write_log(f"{job} failed: {msg}")
        self._refresh_vram()
        if not self._self_test_mode:
            try:
                from tkinter import messagebox

                messagebox.showerror("Mosaic Restore", msg, parent=self.master)
            except Exception:
                pass

    def _toggle_preview(self) -> None:
        if not hasattr(self, 'preview'):
            return
        if getattr(self, 'show_preview_var', None) and self.show_preview_var.get():
            if not self.preview.winfo_ismapped():
                self.preview.pack(fill="both", expand=True, pady=(S(8), 0))
        else:
            if self.preview.winfo_ismapped():
                self.preview.pack_forget()

    def _refresh_vram(self) -> None:
        # Immediate live-hardware refresh after a job finishes/errors; the
        # periodic hardware ticker keeps these values updated afterwards.
        self._sample_hardware()

    # ------------------------------------------------------------------ self-test / demo
    def _populate_demo_state(self) -> None:
        self.preview.show_demo()
        self._last_infer_preview = {"demo": True}
        self.infer_progress.set(62.0, False)
        self.infer_phase_label.configure(text="Restoring…", fg=ACCENT_HI)
        self.infer_chips["frames"].set("16 / 24")
        self.infer_chips["speed"].set("7.31 fps")
        self.infer_chips["eta"].set("00:01")
        self.infer_chips["chunks"].set("4")
        self.infer_log.configure(text="[12:00:04] Chunk 4 · 16/24 frames · 7.31 fps · elapsed 00:02\n[12:00:05] spherical ROI patches restored · seam blend complete")

        self.train_tiles["progress"].set("1/1 · 2")
        self.train_tiles["loss"].set("0.0421")
        self.train_tiles["psnr"].set("38.24 dB")
        self.train_tiles["ssim"].set("0.9929")
        self.train_tiles["f1"].set("0.8450")
        self.train_val_line.configure(text="Best validation: PSNR 38.24 dB · SSIM 0.9929 · Mask F1 0.8450 · Seam 0.0015")
        self.train_best_label.configure(text="Best checkpoint: best.pt")
        self.train_progress.set(100.0, True)
        self.train_phase_label.configure(text="Completed", fg=OK)
        self.train_chips["step"].set("2 / 2")
        self.train_chips["speed"].set("1.60")
        self.train_chips["eta"].set("00:00")
        self.train_chips["mode"].set(self.train_mode_var.get())
        self.train_log.configure(text="[12:00:02] epoch 1/1 step 2 loss=0.0421 charb=0.0301 mask=0.1120 lr=1.02e-04\n[12:00:03] saved best checkpoint psnr=38.2441")

    def run_self_test(self, snapshots_dir: str | Path | None = None) -> int:
        self._self_test_mode = True
        self.master.update_idletasks()
        self.master.update()
        if not self._wait_env_ready(timeout=90.0):
            raise RuntimeError("environment check did not finish in time")
        self._populate_demo_state()
        self.master.update_idletasks()
        self.master.update()

        # Exercise all three views and the spherical inspector interaction.
        for key in ("infer", "train", "inspect"):
            self.show_tab(key)
            self.master.update_idletasks()
            self.master.update()
            time.sleep(0.08)
            self.master.update()
        # The Train form (with video input + extraction controls) must fit the
        # fixed no-scroll layout at 1366x768.
        self.show_tab("train")
        self.master.update_idletasks()
        self.master.update()
        train_tab = self.tab_train
        if train_tab.winfo_reqheight() > train_tab.winfo_height() + 1:
            raise RuntimeError(
                f"train tab overflows viewport: req={train_tab.winfo_reqheight()} > {train_tab.winfo_height()}"
            )
        self._select_inspector_point(math.radians(20.0), math.radians(15.0))
        self.master.update_idletasks()
        self.master.update()
        if self.inspect_vars["direction"].get() == "—":
            raise RuntimeError("inspector did not populate readout")
        if not self.preview._arrays:
            raise RuntimeError("preview panels were not populated")

        # In-app log viewer must open without any external process/terminal.
        self.open_log()
        self.master.update_idletasks()
        self.master.update()
        if self._log_viewer is None or not self._log_viewer.exists():
            raise RuntimeError("in-app log viewer failed to open")
        viewer = self._log_viewer
        time.sleep(0.08)
        self.master.update()
        if viewer.top.winfo_class() != "Toplevel":
            raise RuntimeError("log viewer is not an in-app Toplevel")
        viewer.close()
        self.master.update()

        if snapshots_dir:
            out = Path(snapshots_dir)
            out.mkdir(parents=True, exist_ok=True)
            try:
                from PIL import ImageGrab
            except Exception as exc:
                raise RuntimeError(f"PIL.ImageGrab unavailable: {exc}") from exc
            for key in ("infer", "train", "inspect"):
                self.show_tab(key)
                self.master.update_idletasks()
                self.master.update()
                if key == "inspect":
                    self._render_inspector()
                time.sleep(0.18)
                self.master.update()
                x = max(0, int(self.master.winfo_rootx()))
                y = max(0, int(self.master.winfo_rooty()))
                w = max(1, int(self.master.winfo_width()))
                h = max(1, int(self.master.winfo_height()))
                ImageGrab.grab(bbox=(x, y, x + w, y + h)).save(out / f"{key}.png")
            self.show_tab("infer")
            self.master.update_idletasks()
            self.master.update()
        return 0


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Mosaic Restore — spherical-first restoration studio")
    parser.add_argument("--self-test", action="store_true", help="Run a headless-friendly GUI self-test and exit.")
    parser.add_argument("--self-test-snapshots", metavar="DIR", default=None, help="Self-test and save view snapshots to DIR.")
    args = parser.parse_args(argv)

    try:
        root = tk.Tk(className="MosaicRestore")
    except tk.TclError as exc:
        print(f"ERROR: cannot open display: {exc}", file=sys.stderr)
        return 2
    app = MosaicRestoreGUI(root)

    if args.self_test or args.self_test_snapshots:
        state = {"rc": 1}

        def runner() -> None:
            try:
                rc = app.run_self_test(args.self_test_snapshots)
                state["rc"] = rc
                if args.self_test_snapshots:
                    print(f"GUI_SNAPSHOTS_OK {args.self_test_snapshots}")
            except Exception:
                traceback.print_exc()
                state["rc"] = 1
            finally:
                try:
                    root.destroy()
                except Exception:
                    pass

        root.after(120, runner)
        root.mainloop()
        if state["rc"] == 0:
            print("GUI_SELF_TEST_OK")
        else:
            print("GUI_SELF_TEST_FAILED", file=sys.stderr)
        return int(state["rc"])

    root.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
