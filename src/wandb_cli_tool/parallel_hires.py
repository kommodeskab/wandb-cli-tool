"""High-resolution Pillow renderers for Parallel Coordinates, Scatter, PCA, and Line plots
(optional `hires` mode). UI-free; renders with 2x supersampling and readable cell-scaled fonts."""

from __future__ import annotations

import math
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Sequence

from .charts import DEFAULT_FONT_SIZE, ChartOptions
from .crossplots import (
    WALLTIME_FIELD,
    ParallelAxis,
    ParallelCoordsData,
    PCAData,
    ScatterData,
    fmt_tick,
    fmt_walltime_tick,
    gradient_rgb,
)
from .palette import hex_to_rgb
from .series import Point

if TYPE_CHECKING:
    from PIL import Image as PILImage

SCALE = 2  # 2x supersampling for crisp anti-aliased lines and rotated text
MIN_W, MIN_H = 320, 180
MAX_LABEL_CHARS = 24
ROTATE_DEG = 24


_FONT_CANDIDATES = (
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/TTF/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    "/usr/share/fonts/liberation-sans/LiberationSans-Regular.ttf",
    "/System/Library/Fonts/Supplemental/Arial.ttf",
    "/System/Library/Fonts/Helvetica.ttc",
    "C:/Windows/Fonts/segoeui.ttf",
    "C:/Windows/Fonts/arial.ttf",
)


@lru_cache(maxsize=64)
def _load_font(size: int):
    from PIL import ImageFont

    for candidate in _FONT_CANDIDATES:
        if Path(candidate).is_file():
            try:
                return ImageFont.truetype(candidate, size=size)
            except OSError:
                continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def _vis_scale(cell_h: float) -> float:
    return max(0.85, min(2.4, float(cell_h) / 20.0))


def _render_text_rgba(text: str, font, rgba: tuple[int, int, int, int], pad: int = 8):
    from PIL import Image, ImageDraw

    probe = ImageDraw.Draw(Image.new("RGBA", (1, 1), (0, 0, 0, 0)))
    bbox = probe.textbbox((0, 0), text, font=font)
    w = max(1, bbox[2] - bbox[0])
    h = max(1, bbox[3] - bbox[1])
    img = Image.new("RGBA", (w + pad * 2, h + pad * 2), (0, 0, 0, 0))
    ImageDraw.Draw(img).text((pad - bbox[0], pad - bbox[1]), text, font=font, fill=rgba)
    return img


def _resolve_fonts(font_size: float | None, cell_h: float = 20.0, max_h: int = 2000):
    """Return `(title_font, tick_font, title_px, tick_px)` in 2x-supersampled pixels."""
    scale = (font_size if font_size is not None else DEFAULT_FONT_SIZE) / DEFAULT_FONT_SIZE
    unit = max(16.0, float(cell_h)) * scale
    title_px = max(20, min(max(36, max_h // 7), round(unit * 2.0)))
    tick_px = max(16, min(max(30, max_h // 8), round(unit * 1.7)))
    return _load_font(title_px), _load_font(tick_px), title_px, tick_px


def _text_size(draw, text: str, font) -> tuple[int, int]:
    bbox = draw.textbbox((0, 0), text, font=font)
    return max(1, bbox[2] - bbox[0]), max(1, bbox[3] - bbox[1])


def _axis_ticks(axis: ParallelAxis) -> list[tuple[float, str]]:
    """Return `(normalized_y in [0, 1], label)` pairs for an axis."""
    if axis.categorical:
        cats = axis.categories
        if not cats:
            return []
        if len(cats) == 1:
            return [(0.5, cats[0][:14])]
        step = max(1, math.ceil(len(cats) / 8))
        out = [
            (i / (len(cats) - 1), cats[i] if len(cats[i]) <= 14 else cats[i][:13] + "…")
            for i in range(0, len(cats), step)
        ]
        if out[-1][0] < 1.0:
            last = cats[-1] if len(cats[-1]) <= 14 else cats[-1][:13] + "…"
            out.append((1.0, last))
        return out

    if axis.lo is None or axis.hi is None:
        return [(0.5, "—")]
    lo, hi = axis.lo, axis.hi
    if hi <= lo:
        label = fmt_walltime_tick(lo, 0.0) if axis.field == WALLTIME_FIELD else fmt_tick(lo)
        return [(0.5, label)]
    fracs = (0.0, 0.25, 0.5, 0.75, 1.0)
    out = []
    for f in fracs:
        if axis.is_log and lo > 0 and hi > 0:
            val = 10.0 ** (math.log10(lo) + f * (math.log10(hi) - math.log10(lo)))
        else:
            val = lo + f * (hi - lo)
        label = fmt_walltime_tick(val, hi - lo) if axis.field == WALLTIME_FIELD else fmt_tick(val)
        out.append((f, label))
    return out


def render_parallel_coords_pil(
    data: ParallelCoordsData,
    width_px: int,
    height_px: int,
    *,
    font_size: float | None = None,
    cell_h: float = 20.0,
    dark: bool = True,
    bg_rgb: tuple[int, int, int] | None = None,
) -> "PILImage.Image":
    """Render `data` into an RGB `PIL.Image` of size `(max(320, width_px), max(180, height_px))`."""
    from PIL import Image, ImageDraw

    w = max(MIN_W, int(width_px))
    h = max(MIN_H, int(height_px))
    W, H = w * SCALE, h * SCALE

    bg = bg_rgb or ((18, 20, 26) if dark else (248, 249, 251))
    axis_color = (110, 118, 134, 210) if dark else (130, 138, 154, 215)
    text_rgb = (232, 236, 244) if dark else (28, 32, 42)
    muted_rgb = (180, 188, 204) if dark else (76, 84, 98)
    pill_rgba = (*bg, 215)
    border_rgb = (66, 72, 88) if dark else (190, 196, 208)

    base = Image.new("RGBA", (W, H), (*bg, 255))
    draw = ImageDraw.Draw(base)

    title_font, tick_font, _title_px, tick_px = _resolve_fonts(font_size, cell_h, H)
    vs = _vis_scale(cell_h)

    rotated_labels: list[Image.Image] = []
    max_lbl_h = 0
    for ax in data.axes:
        raw = f"{ax.label} (log)" if ax.is_log else ax.label
        if len(raw) > MAX_LABEL_CHARS:
            raw = raw[: MAX_LABEL_CHARS - 1] + "…"
        lbl_img = _render_text_rgba(raw, title_font, (*text_rgb, 255), pad=8)
        rot = lbl_img.rotate(ROTATE_DEG, resample=Image.Resampling.BICUBIC, expand=True)
        rotated_labels.append(rot)
        max_lbl_h = max(max_lbl_h, rot.height)

    cbar_w = max(20, min(38, W // 44))
    cbar_gap = max(24, int(W * 0.02))
    goal_w = max(_text_size(draw, "worst", tick_font)[0], _text_size(draw, "best", tick_font)[0])
    pad_top = max(max_lbl_h + 24, int(H * 0.16))
    pad_bottom = max(tick_px + 28, int(H * 0.08))
    pad_left = max(56, int(W * 0.05))
    pad_right = cbar_gap + cbar_w + goal_w + 30

    y_top = min(pad_top, max(40, int(H * 0.42)))
    y_bottom = max(y_top + 60, H - pad_bottom)
    x_left = pad_left
    x_right = max(x_left + 80, W - pad_right)

    n_axes = len(data.axes)
    axis_xs = [
        x_left if n_axes == 1 else x_left + (x_right - x_left) * k / (n_axes - 1)
        for k in range(n_axes)
    ]

    def y_to_px(y_norm: float) -> float:
        return y_bottom - y_norm * (y_bottom - y_top)

    axis_w = max(2, round(2 * vs))
    for x in axis_xs[:-1]:
        draw.line([(x, y_top), (x, y_bottom)], fill=axis_color, width=axis_w)

    poly_layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    poly_draw = ImageDraw.Draw(poly_layer)
    total_runs = len(data.runs)
    for idx, run in enumerate(data.runs):
        rank_frac = idx / max(total_runs - 1, 1) if total_runs > 1 else 1.0
        rgb = gradient_rgb(run.goodness, dark)
        if total_runs <= 12:
            alpha = 215
            width_px_line = max(3, round(4 * vs))
        else:
            alpha = round(105 + 140 * rank_frac)
            width_px_line = max(3, round((5 if rank_frac >= 0.75 else 3) * vs))
        rgba = (*rgb, alpha)
        for seg in run.segments:
            pts = [(axis_xs[int(k)], y_to_px(y)) for k, y in seg]
            if len(pts) == 1:
                px, py = pts[0]
                r = max(5, round(7 * vs))
                poly_draw.ellipse((px - r, py - r, px + r, py + r), fill=rgba)
            else:
                poly_draw.line(pts, fill=rgba, width=width_px_line, joint="curve")
                vr = max(2, round((3 if total_runs > 25 else 4) * vs))
                for px, py in pts:
                    poly_draw.ellipse((px - vr, py - vr, px + vr, py + vr), fill=rgba)
    base = Image.alpha_composite(base, poly_layer)
    draw = ImageDraw.Draw(base)

    score_x = axis_xs[-1]
    score_w = max(4, round(6 * vs))
    grad_steps = max(40, int(y_bottom - y_top))
    for s in range(grad_steps):
        f0 = s / grad_steps
        f1 = (s + 1) / grad_steps
        fm = (f0 + f1) / 2.0
        t = fm if data.higher_is_better else (1.0 - fm)
        draw.line([(score_x, y_to_px(f0)), (score_x, y_to_px(f1))], fill=(*gradient_rgb(t, dark), 255), width=score_w)

    cbar_x0 = x_right + cbar_gap
    cbar_x1 = cbar_x0 + cbar_w
    for py in range(int(y_top), int(y_bottom) + 1):
        y_norm = (y_bottom - py) / max(1.0, y_bottom - y_top)
        t = y_norm if data.higher_is_better else (1.0 - y_norm)
        draw.line([(cbar_x0, py), (cbar_x1, py)], fill=(*gradient_rgb(t, dark), 255), width=1)
    draw.rectangle((cbar_x0, y_top, cbar_x1, y_bottom), outline=(*border_rgb, 255), width=axis_w)
    goal_top = "best" if data.higher_is_better else "worst"
    goal_bot = "worst" if data.higher_is_better else "best"
    bt = draw.textbbox((0, 0), goal_top, font=tick_font)
    bb = draw.textbbox((0, 0), goal_bot, font=tick_font)
    draw.text((cbar_x1 + 10, max(2, int(y_top - bt[1]))), goal_top, font=tick_font, fill=(*muted_rgb, 255))
    draw.text((cbar_x1 + 10, min(H - (bb[3] - bb[1]) - 2, int(y_bottom - (bb[3] - bb[1]) - bb[1]))), goal_bot, font=tick_font, fill=(*muted_rgb, 255))

    pill_layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    pill_draw = ImageDraw.Draw(pill_layer)
    for k, (ax, x) in enumerate(zip(data.axes, axis_xs)):
        ticks = _axis_ticks(ax)
        for y_norm, label in ticks:
            py = y_to_px(y_norm)
            pill_draw.line([(x - 7, py), (x + 7, py)], fill=(*text_rgb, 200), width=2)
            tw, th = _text_size(pill_draw, label, tick_font)
            if k == n_axes - 1:
                tx = x - tw - 12
            elif k == 0:
                tx = x + 12
            else:
                tx = x - tw // 2
            tx = max(4, min(W - tw - 8, tx))
            ty = max(y_top - th // 2, min(y_bottom - th // 2, py - th // 2))
            pill_draw.rounded_rectangle((tx - 4, ty - 2, tx + tw + 4, ty + th + 2), radius=4, fill=pill_rgba)
            pill_draw.text((tx, ty), label, font=tick_font, fill=(*text_rgb, 245))
    base = Image.alpha_composite(base, pill_layer)

    for x, rot in zip(axis_xs, rotated_labels):
        px = int(x - min(22, rot.width // 5))
        py = int(y_top - rot.height - 10)
        px = max(4, min(W - rot.width - 4, px))
        py = max(2, py)
        base.alpha_composite(rot, dest=(px, py))

    return base.convert("RGB").resize((w, h), Image.Resampling.BILINEAR)


# ---- Shared Cartesian helpers for high-res Scatter, PCA, and Line plots --------------------


def _axis_range(
    values: Sequence[float],
    fixed_lo: float | None,
    fixed_hi: float | None,
    is_log: bool,
) -> tuple[float, float]:
    """Compute plotted-space `(lo, hi)` (log10-transformed when `is_log`)."""
    def _xf(v: float) -> float:
        return math.log10(v) if is_log else v

    pts = [_xf(v) for v in values if (not is_log or v > 0) and math.isfinite(v)]
    lo = _xf(fixed_lo) if (fixed_lo is not None and (not is_log or fixed_lo > 0)) else (min(pts) if pts else 0.0)
    hi = _xf(fixed_hi) if (fixed_hi is not None and (not is_log or fixed_hi > 0)) else (max(pts) if pts else 1.0)
    if hi <= lo:
        pad = abs(lo) * 0.1 if abs(lo) > 1e-12 else 0.5
        lo -= pad
        hi += pad
    else:
        pad = (hi - lo) * 0.05
        if fixed_lo is None:
            lo -= pad
        if fixed_hi is None:
            hi += pad
    return lo, hi


def _auto_ticks(lo: float, hi: float, is_log: bool, is_walltime: bool = False, count: int = 5) -> list[tuple[float, str]]:
    """Return `(plotted_coord, label)` tick pairs across `[lo, hi]`."""
    if is_log:
        e_lo = math.floor(lo)
        e_hi = math.ceil(hi)
        ticks: list[tuple[float, str]] = []
        if e_hi - e_lo <= 8:
            for e in range(e_lo, e_hi + 1):
                if lo - 1e-9 <= e <= hi + 1e-9:
                    ticks.append((float(e), fmt_tick(10.0**e)))
        if len(ticks) >= 2:
            return ticks
    out: list[tuple[float, str]] = []
    span = max(hi - lo, 1e-12)
    n = max(2, count)
    for i in range(n):
        u = lo + span * (i / (n - 1))
        val = 10.0**u if is_log else u
        lbl = fmt_walltime_tick(val, span) if (is_walltime and not is_log) else fmt_tick(val)
        out.append((u, lbl))
    return out


def _draw_legend_pill(draw, items: Sequence[tuple[tuple[int, int, int], str]], x_right: int, y_top: int, font, tick_px: int, bg, border, text_rgb) -> None:
    """Draw a compact top-right legend pill inside the plot frame, scaled to `tick_px`."""
    if not items:
        return
    swatch = max(18, round(tick_px * 0.9))
    gap = max(8, round(tick_px * 0.35))
    pad_x = max(10, round(tick_px * 0.45))
    pad_y = max(8, round(tick_px * 0.35))
    sample_h = _text_size(draw, "Ag", font)[1]
    row_h = max(swatch, sample_h) + max(6, round(tick_px * 0.28))
    max_tw = max(_text_size(draw, label[:28], font)[0] for _, label in items)
    box_w = swatch + gap + max_tw + pad_x * 2
    box_h = len(items) * row_h + pad_y * 2
    x1 = x_right - 14
    x0 = x1 - box_w
    y0 = y_top + 14
    y1 = y0 + box_h
    draw.rounded_rectangle((x0, y0, x1, y1), radius=8, fill=(*bg, 232), outline=(*border, 225), width=2)
    for idx, (rgb, label) in enumerate(items):
        cy = y0 + pad_y + idx * row_h + row_h // 2
        short = label if len(label) <= 28 else label[:27] + "…"
        draw.line([(x0 + pad_x, cy), (x0 + pad_x + swatch, cy)], fill=(*rgb, 255), width=max(5, round(tick_px * 0.2)))
        th = _text_size(draw, short, font)[1]
        draw.text((x0 + pad_x + swatch + gap, cy - th // 2 - 1), short, font=font, fill=(*text_rgb, 245))


def _render_y_label(base, y_label: str, font, text_rgb, y_top: int, y_bottom: int) -> None:
    from PIL import Image

    if not y_label:
        return
    raw = y_label if len(y_label) <= 32 else y_label[:31] + "…"
    lbl = _render_text_rgba(raw, font, (*text_rgb, 245), pad=8)
    rot = lbl.rotate(90, resample=Image.Resampling.BICUBIC, expand=True)
    py = int((y_top + y_bottom) / 2 - rot.height / 2)
    base.alpha_composite(rot, dest=(10, max(4, py)))


def _measure_cartesian_margins(
    draw,
    W: int,
    H: int,
    y_ticks: Sequence[tuple[float, str]],
    y_label: str,
    x_label: str,
    title_font,
    tick_font,
    title_px: int,
    tick_px: int,
    *,
    show_cbar: bool = False,
    cbar_labels: Sequence[str] = (),
    color_label: str = "",
) -> tuple[int, int, int, int, int, int]:
    """Compute `(x_left, x_right, y_top, y_bottom, cbar_w, cbar_gap)` dynamically from text sizes."""
    max_ytw = max((_text_size(draw, lbl[:12], tick_font)[0] for _, lbl in y_ticks), default=24)
    y_lbl_w = (_text_size(draw, "Ag", title_font)[1] + 22) if y_label else 0
    pad_left = min(int(W * 0.34), max(84, y_lbl_w + max_ytw + 30))

    cbar_w = max(20, min(36, W // 46)) if show_cbar else 0
    cbar_gap = max(22, int(W * 0.02)) if show_cbar else 0
    cbar_txt_w = max((_text_size(draw, s, tick_font)[0] for s in cbar_labels), default=0)
    short_cl = color_label[:14] if color_label else ""
    if show_cbar:
        lbl_w = _text_size(draw, short_cl, tick_font)[0] if short_cl else 0
        pad_right = min(int(W * 0.28), cbar_gap + cbar_w + max(cbar_txt_w + 20, lbl_w - cbar_w + 16))
    else:
        pad_right = max(36, int(W * 0.035))

    cbar_hdr_h = (_text_size(draw, short_cl, tick_font)[1] + 24) if (show_cbar and short_cl) else 0
    pad_top = max(32, cbar_hdr_h, tick_px // 2 + 18)

    x_lbl_h = (_text_size(draw, "Ag", title_font)[1] + 18) if x_label else 10
    tick_h = _text_size(draw, "Ag", tick_font)[1]
    pad_bottom = min(int(H * 0.32), max(68, tick_h + x_lbl_h + 26))

    x_left = pad_left
    x_right = max(x_left + 80, W - pad_right)
    y_top = pad_top
    y_bottom = max(y_top + 60, H - pad_bottom)
    return x_left, x_right, y_top, y_bottom, cbar_w, cbar_gap


def _draw_colorbar(draw, x_right: int, cbar_gap: int, cbar_w: int, y_top: int, y_bottom: int, lo: float, hi: float, higher_is_better: bool, color_label: str, tick_font, tick_px: int, dark: bool, border_rgb, muted_rgb, H: int, W: int = 0) -> None:
    cbar_x0 = x_right + cbar_gap
    cbar_x1 = cbar_x0 + cbar_w
    for py in range(int(y_top), int(y_bottom) + 1):
        y_norm = (y_bottom - py) / max(1.0, y_bottom - y_top)
        t = y_norm if higher_is_better else (1.0 - y_norm)
        draw.line([(cbar_x0, py), (cbar_x1, py)], fill=(*gradient_rgb(t, dark), 255), width=1)
    draw.rectangle((cbar_x0, y_top, cbar_x1, y_bottom), outline=(*border_rgb, 255), width=2)
    top_val = fmt_tick(hi if higher_is_better else lo)
    bot_val = fmt_tick(lo if higher_is_better else hi)
    bbox_t = draw.textbbox((0, 0), top_val, font=tick_font)
    bbox_b = draw.textbbox((0, 0), bot_val, font=tick_font)
    ty_top = max(2, int(y_top - bbox_t[1]))
    bh = bbox_b[3] - bbox_b[1]
    ty_bot = min(H - bh - 2, int(y_bottom - bh - bbox_b[1]))
    draw.text((cbar_x1 + 10, ty_top), top_val, font=tick_font, fill=(*muted_rgb, 255))
    draw.text((cbar_x1 + 10, ty_bot), bot_val, font=tick_font, fill=(*muted_rgb, 255))
    if color_label:
        short = color_label if len(color_label) <= 14 else color_label[:13] + "…"
        cb = draw.textbbox((0, 0), short, font=tick_font)
        ctw = cb[2] - cb[0]
        cth = cb[3] - cb[1]
        max_val_w = max(bbox_t[2] - bbox_t[0], bbox_b[2] - bbox_b[0])
        block_x0 = cbar_x0
        block_x1 = cbar_x1 + 10 + max_val_w
        raw_cx = int((block_x0 + block_x1 - ctw) / 2)
        min_cx = int(x_right + 6)
        max_cx = max(min_cx, W - ctw - 6) if W else raw_cx
        cx = max(min_cx, min(max_cx, raw_cx)) - cb[0]
        cy = max(4 - cb[1], int(y_top - cth - 12 - cb[1]))
        draw.text((cx, cy), short, font=tick_font, fill=(*muted_rgb, 255))


def _draw_xy_ticks(draw, x_ticks, y_ticks, coord_to_px_x, coord_to_px_y, x_left, x_right, y_top, y_bottom, W, axis_color, text_rgb, tick_font, axis_w: int = 2) -> None:
    last_tx_end = -10**9
    for u, lbl in x_ticks:
        px = coord_to_px_x(u)
        if not (x_left - 2 <= px <= x_right + 2):
            continue
        draw.line([(px, y_bottom), (px, y_bottom + 7)], fill=axis_color, width=axis_w)
        short = lbl if len(lbl) <= 14 else lbl[:13] + "…"
        tw, _ = _text_size(draw, short, tick_font)
        tx = max(4, min(W - tw - 4, int(px - tw / 2)))
        if tx >= last_tx_end + 10:
            draw.text((tx, int(y_bottom + 12)), short, font=tick_font, fill=(*text_rgb, 240))
            last_tx_end = tx + tw

    for v, lbl in y_ticks:
        py = coord_to_px_y(v)
        if not (y_top - 2 <= py <= y_bottom + 2):
            continue
        draw.line([(x_left - 7, py), (x_left, py)], fill=axis_color, width=axis_w)
        short = lbl if len(lbl) <= 12 else lbl[:11] + "…"
        bbox = draw.textbbox((0, 0), short, font=tick_font)
        tw = max(1, bbox[2] - bbox[0])
        th = max(1, bbox[3] - bbox[1])
        tx = max(4, int(x_left - tw - 14))
        ty = max(2, min(int(y_bottom - th), int(py - th / 2 - bbox[1])))
        draw.text((tx, ty), short, font=tick_font, fill=(*text_rgb, 240))


def render_scatter_pil(
    data: ScatterData,
    x_label: str,
    y_label: str,
    opts: ChartOptions,
    width_px: int,
    height_px: int,
    *,
    color_label: str = "",
    cell_h: float = 20.0,
    dark: bool = True,
    bg_rgb: tuple[int, int, int] | None = None,
) -> "PILImage.Image":
    """Render a cross-run `ScatterData` plot at 2x supersampling."""
    from PIL import Image, ImageDraw

    w = max(MIN_W, int(width_px))
    h = max(MIN_H, int(height_px))
    W, H = w * SCALE, h * SCALE

    bg = bg_rgb or ((18, 20, 26) if dark else (248, 249, 251))
    axis_color = (120, 128, 144, 220) if dark else (108, 116, 130, 225)
    grid_color = (56, 62, 74, 150) if dark else (208, 214, 224, 190)
    text_rgb = (232, 236, 244) if dark else (28, 32, 42)
    muted_rgb = (180, 188, 204) if dark else (76, 84, 98)
    border_rgb = (78, 86, 104) if dark else (182, 188, 200)
    dot_edge = (20, 22, 28, 200) if dark else (255, 255, 255, 220)
    reg_rgb = (248, 249, 250) if dark else (26, 26, 26)
    par_rgb = (255, 95, 135) if dark else (194, 24, 91)

    base = Image.new("RGBA", (W, H), (*bg, 255))
    draw = ImageDraw.Draw(base)
    title_font, tick_font, title_px, tick_px = _resolve_fonts(opts.font_size, cell_h, H)
    vs = _vis_scale(cell_h)
    axis_w = max(2, round(2 * vs))
    line_w = max(3, round(4 * vs))

    xs_all = [p.x for p in data.points]
    ys_all = [p.y for p in data.points]
    if data.regression is not None:
        xs_all.extend(p[0] for p in data.regression.line)
        ys_all.extend(p[1] for p in data.regression.line)
    if data.pareto_line:
        xs_all.extend(p[0] for p in data.pareto_line)
        ys_all.extend(p[1] for p in data.pareto_line)

    if data.x_categorical and data.x_ticks and opts.xmin is None and opts.xmax is None:
        x_lo, x_hi = -0.35, float(len(data.x_ticks) - 1) + 0.35
    else:
        x_lo, x_hi = _axis_range(xs_all, opts.xmin, opts.xmax, opts.logx)
    y_lo, y_hi = _axis_range(ys_all, opts.ymin, opts.ymax, opts.logy)

    x_ticks = (
        [(math.log10(t) if opts.logx else t, lbl) for t, lbl in data.x_ticks if (not opts.logx or t > 0)]
        if data.x_ticks
        else _auto_ticks(x_lo, x_hi, opts.logx, count=6)
    )
    y_ticks = (
        [(math.log10(t) if opts.logy else t, lbl) for t, lbl in data.y_ticks if (not opts.logy or t > 0)]
        if data.y_ticks
        else _auto_ticks(y_lo, y_hi, opts.logy, count=5)
    )

    show_cbar = data.color_mode == "metric" and data.color_lo is not None and data.color_hi is not None
    cbar_labels = (
        (fmt_tick(data.color_lo), fmt_tick(data.color_hi))
        if show_cbar and data.color_lo is not None and data.color_hi is not None
        else ()
    )
    x_left, x_right, y_top, y_bottom, cbar_w, cbar_gap = _measure_cartesian_margins(
        draw, W, H, y_ticks, y_label, x_label, title_font, tick_font, title_px, tick_px,
        show_cbar=show_cbar, cbar_labels=cbar_labels, color_label=color_label,
    )

    def coord_to_px_x(u: float) -> float:
        return x_left + (u - x_lo) / max(1e-12, x_hi - x_lo) * (x_right - x_left)

    def coord_to_px_y(v: float) -> float:
        return y_bottom - (v - y_lo) / max(1e-12, y_hi - y_lo) * (y_bottom - y_top)

    def to_local(x: float, y: float) -> tuple[float, float]:
        tx = math.log10(x) if opts.logx else x
        ty = math.log10(y) if opts.logy else y
        return coord_to_px_x(tx) - x_left, coord_to_px_y(ty) - y_top

    if opts.grid:
        for u, _ in x_ticks:
            px = coord_to_px_x(u)
            if x_left <= px <= x_right:
                draw.line([(px, y_top), (px, y_bottom)], fill=grid_color, width=1)
        for v, _ in y_ticks:
            py = coord_to_px_y(v)
            if y_top <= py <= y_bottom:
                draw.line([(x_left, py), (x_right, py)], fill=grid_color, width=1)

    layer = Image.new("RGBA", (max(1, int(x_right - x_left)), max(1, int(y_bottom - y_top))), (0, 0, 0, 0))
    ldraw = ImageDraw.Draw(layer)
    base_r = 10 if len(data.points) <= 40 else (8 if len(data.points) <= 150 else 5)
    r = max(4, round(base_r * vs))
    dot_ow = max(2, round(2 * vs))
    for pt in data.points:
        if (opts.logx and pt.x <= 0) or (opts.logy and pt.y <= 0):
            continue
        lx, ly = to_local(pt.x, pt.y)
        rgb = hex_to_rgb(pt.color)
        ldraw.ellipse((lx - r, ly - r, lx + r, ly + r), fill=(*rgb, 232), outline=dot_edge, width=dot_ow)

    legend_items: list[tuple[tuple[int, int, int], str]] = []
    if data.regression is not None:
        rpts = [to_local(x, y) for x, y in data.regression.line if (not opts.logx or x > 0) and (not opts.logy or y > 0)]
        if len(rpts) >= 2:
            ldraw.line(rpts, fill=(*reg_rgb, 240), width=line_w)
        legend_items.append((reg_rgb, f"OLS (R²={data.regression.r_squared:.3f})"))

    if data.pareto_line:
        ppts = [to_local(x, y) for x, y in data.pareto_line if (not opts.logx or x > 0) and (not opts.logy or y > 0)]
        if len(ppts) >= 2:
            ldraw.line(ppts, fill=(*par_rgb, 245), width=line_w)
        legend_items.append((par_rgb, f"Pareto {data.pareto_mode}"))

    base.alpha_composite(layer, dest=(int(x_left), int(y_top)))
    draw = ImageDraw.Draw(base)

    draw.rectangle((x_left, y_top, x_right, y_bottom), outline=axis_color, width=axis_w)
    _draw_xy_ticks(draw, x_ticks, y_ticks, coord_to_px_x, coord_to_px_y, x_left, x_right, y_top, y_bottom, W, axis_color, text_rgb, tick_font, axis_w=axis_w)

    if x_label:
        raw_x = x_label if len(x_label) <= 44 else x_label[:43] + "…"
        tw, th = _text_size(draw, raw_x, title_font)
        draw.text((int((x_left + x_right) / 2 - tw / 2), int(H - th - 12)), raw_x, font=title_font, fill=(*text_rgb, 245))
    if y_label:
        _render_y_label(base, y_label, title_font, text_rgb, y_top, y_bottom)
        draw = ImageDraw.Draw(base)

    if show_cbar and data.color_lo is not None and data.color_hi is not None:
        _draw_colorbar(
            draw, x_right, cbar_gap, cbar_w, y_top, y_bottom,
            data.color_lo, data.color_hi, data.higher_is_better, color_label,
            tick_font, tick_px, dark, border_rgb, muted_rgb, H, W=W,
        )

    if legend_items:
        _draw_legend_pill(draw, legend_items, int(x_right), int(y_top), tick_font, tick_px, bg, border_rgb, text_rgb)

    return base.convert("RGB").resize((w, h), Image.Resampling.BILINEAR)


def render_pca_pil(
    data: PCAData,
    x_label: str,
    y_label: str,
    opts: ChartOptions,
    width_px: int,
    height_px: int,
    *,
    color_label: str = "",
    cell_h: float = 20.0,
    dark: bool = True,
    bg_rgb: tuple[int, int, int] | None = None,
) -> "PILImage.Image":
    """Render a 2D `PCAData` projection at 2x supersampling with a right-side Viridis colorbar."""
    from PIL import Image, ImageDraw

    w = max(MIN_W, int(width_px))
    h = max(MIN_H, int(height_px))
    W, H = w * SCALE, h * SCALE

    bg = bg_rgb or ((18, 20, 26) if dark else (248, 249, 251))
    axis_color = (120, 128, 144, 220) if dark else (108, 116, 130, 225)
    grid_color = (56, 62, 74, 150) if dark else (208, 214, 224, 190)
    text_rgb = (232, 236, 244) if dark else (28, 32, 42)
    muted_rgb = (180, 188, 204) if dark else (76, 84, 98)
    border_rgb = (78, 86, 104) if dark else (182, 188, 200)
    dot_edge = (20, 22, 28, 200) if dark else (255, 255, 255, 220)

    base = Image.new("RGBA", (W, H), (*bg, 255))
    draw = ImageDraw.Draw(base)
    title_font, tick_font, title_px, tick_px = _resolve_fonts(opts.font_size, cell_h, H)
    vs = _vis_scale(cell_h)
    axis_w = max(2, round(2 * vs))
    line_w = max(3, round(4 * vs))

    xs_all = [p.pc1 for p in data.points]
    ys_all = [p.pc2 for p in data.points]
    x_lo, x_hi = _axis_range(xs_all, opts.xmin, opts.xmax, False)
    y_lo, y_hi = _axis_range(ys_all, opts.ymin, opts.ymax, False)
    x_ticks = _auto_ticks(x_lo, x_hi, False, count=6)
    y_ticks = _auto_ticks(y_lo, y_hi, False, count=5)

    cbar_labels = (fmt_tick(data.objective_lo), fmt_tick(data.objective_hi))
    x_left, x_right, y_top, y_bottom, cbar_w, cbar_gap = _measure_cartesian_margins(
        draw, W, H, y_ticks, y_label, x_label, title_font, tick_font, title_px, tick_px,
        show_cbar=True, cbar_labels=cbar_labels, color_label=color_label,
    )

    def coord_to_px_x(u: float) -> float:
        return x_left + (u - x_lo) / max(1e-12, x_hi - x_lo) * (x_right - x_left)

    def coord_to_px_y(v: float) -> float:
        return y_bottom - (v - y_lo) / max(1e-12, y_hi - y_lo) * (y_bottom - y_top)

    if opts.grid:
        for u, _ in x_ticks:
            px = coord_to_px_x(u)
            if x_left <= px <= x_right:
                draw.line([(px, y_top), (px, y_bottom)], fill=grid_color, width=1)
        for v, _ in y_ticks:
            py = coord_to_px_y(v)
            if y_top <= py <= y_bottom:
                draw.line([(x_left, py), (x_right, py)], fill=grid_color, width=1)

    layer = Image.new("RGBA", (max(1, int(x_right - x_left)), max(1, int(y_bottom - y_top))), (0, 0, 0, 0))
    ldraw = ImageDraw.Draw(layer)
    base_r = 10 if len(data.points) <= 40 else (8 if len(data.points) <= 150 else 5)
    r = max(4, round(base_r * vs))
    dot_ow = max(2, round(2 * vs))
    for pt in data.points:
        lx = coord_to_px_x(pt.pc1) - x_left
        ly = coord_to_px_y(pt.pc2) - y_top
        rgb = hex_to_rgb(pt.color)
        ldraw.ellipse((lx - r, ly - r, lx + r, ly + r), fill=(*rgb, 232), outline=dot_edge, width=dot_ow)

    base.alpha_composite(layer, dest=(int(x_left), int(y_top)))
    draw = ImageDraw.Draw(base)

    draw.rectangle((x_left, y_top, x_right, y_bottom), outline=axis_color, width=axis_w)
    _draw_xy_ticks(draw, x_ticks, y_ticks, coord_to_px_x, coord_to_px_y, x_left, x_right, y_top, y_bottom, W, axis_color, text_rgb, tick_font, axis_w=axis_w)

    if x_label:
        raw_x = x_label if len(x_label) <= 44 else x_label[:43] + "…"
        tw, th = _text_size(draw, raw_x, title_font)
        draw.text((int((x_left + x_right) / 2 - tw / 2), int(H - th - 12)), raw_x, font=title_font, fill=(*text_rgb, 245))
    if y_label:
        _render_y_label(base, y_label, title_font, text_rgb, y_top, y_bottom)
        draw = ImageDraw.Draw(base)

    _draw_colorbar(
        draw, x_right, cbar_gap, cbar_w, y_top, y_bottom,
        data.objective_lo, data.objective_hi, data.higher_is_better, color_label,
        tick_font, tick_px, dark, border_rgb, muted_rgb, H, W=W,
    )

    return base.convert("RGB").resize((w, h), Image.Resampling.BILINEAR)


def render_line_plot_pil(
    series: Sequence[tuple[str, Sequence[Point]]],
    x_label: str,
    opts: ChartOptions,
    width_px: int,
    height_px: int,
    *,
    y_label: str = "",
    x_is_walltime: bool = False,
    legend_items: Sequence[tuple[str, str]] = (),
    cell_h: float = 20.0,
    dark: bool = True,
    bg_rgb: tuple[int, int, int] | None = None,
) -> "PILImage.Image":
    """Render one or more `(hex_color, points)` line series at 2x supersampling.
    `series` must already be in draw order (top-most / lone-point series last)."""
    from PIL import Image, ImageDraw

    w = max(MIN_W, int(width_px))
    h = max(MIN_H, int(height_px))
    W, H = w * SCALE, h * SCALE

    bg = bg_rgb or ((18, 20, 26) if dark else (248, 249, 251))
    axis_color = (120, 128, 144, 220) if dark else (108, 116, 130, 225)
    grid_color = (56, 62, 74, 150) if dark else (208, 214, 224, 190)
    text_rgb = (232, 236, 244) if dark else (28, 32, 42)
    muted_rgb = (180, 188, 204) if dark else (76, 84, 98)
    border_rgb = (78, 86, 104) if dark else (182, 188, 200)

    base = Image.new("RGBA", (W, H), (*bg, 255))
    draw = ImageDraw.Draw(base)
    title_font, tick_font, title_px, tick_px = _resolve_fonts(opts.font_size, cell_h, H)
    vs = _vis_scale(cell_h)
    axis_w = max(2, round(2 * vs))
    line_w = max(3, round(4 * vs))

    filtered: list[tuple[tuple[int, int, int], list[Point]]] = []
    all_xs: list[float] = []
    all_ys: list[float] = []
    for color, pts in series:
        clean = [
            (x, y) for x, y in pts
            if math.isfinite(x) and math.isfinite(y)
            and (not opts.logx or x > 0) and (not opts.logy or y > 0)
        ]
        if not clean:
            continue
        filtered.append((hex_to_rgb(color), clean))
        all_xs.extend(x for x, _ in clean)
        all_ys.extend(y for _, y in clean)

    if not filtered:
        msg = f"No data for x = {x_label}" if x_label else "No data"
        tw, th = _text_size(draw, msg, title_font)
        draw.text(((W - tw) // 2, (H - th) // 2), msg, font=title_font, fill=(*muted_rgb, 240))
        return base.convert("RGB").resize((w, h), Image.Resampling.BILINEAR)

    x_lo, x_hi = _axis_range(all_xs, opts.xmin, opts.xmax, opts.logx)
    y_lo, y_hi = _axis_range(all_ys, opts.ymin, opts.ymax, opts.logy)
    x_ticks = _auto_ticks(x_lo, x_hi, opts.logx, is_walltime=x_is_walltime, count=6)
    y_ticks = _auto_ticks(y_lo, y_hi, opts.logy, count=5)

    x_left, x_right, y_top, y_bottom, _, _ = _measure_cartesian_margins(
        draw, W, H, y_ticks, y_label, x_label, title_font, tick_font, title_px, tick_px,
    )

    def coord_to_px_x(u: float) -> float:
        return x_left + (u - x_lo) / max(1e-12, x_hi - x_lo) * (x_right - x_left)

    def coord_to_px_y(v: float) -> float:
        return y_bottom - (v - y_lo) / max(1e-12, y_hi - y_lo) * (y_bottom - y_top)

    def to_local(x: float, y: float) -> tuple[float, float]:
        tx = math.log10(x) if opts.logx else x
        ty = math.log10(y) if opts.logy else y
        return coord_to_px_x(tx) - x_left, coord_to_px_y(ty) - y_top

    if opts.grid:
        for u, _ in x_ticks:
            px = coord_to_px_x(u)
            if x_left <= px <= x_right:
                draw.line([(px, y_top), (px, y_bottom)], fill=grid_color, width=1)
        for v, _ in y_ticks:
            py = coord_to_px_y(v)
            if y_top <= py <= y_bottom:
                draw.line([(x_left, py), (x_right, py)], fill=grid_color, width=1)

    layer = Image.new("RGBA", (max(1, int(x_right - x_left)), max(1, int(y_bottom - y_top))), (0, 0, 0, 0))
    ldraw = ImageDraw.Draw(layer)
    for rgb, pts in filtered:
        lpts = [to_local(x, y) for x, y in pts]
        if len(lpts) == 1:
            lx, ly = lpts[0]
            r = max(6, round(9 * vs))
            ldraw.ellipse((lx - r, ly - r, lx + r, ly + r), fill=(*rgb, 255))
        else:
            ldraw.line(lpts, fill=(*rgb, 240), width=line_w, joint="curve")

    base.alpha_composite(layer, dest=(int(x_left), int(y_top)))
    draw = ImageDraw.Draw(base)

    draw.rectangle((x_left, y_top, x_right, y_bottom), outline=axis_color, width=axis_w)
    _draw_xy_ticks(draw, x_ticks, y_ticks, coord_to_px_x, coord_to_px_y, x_left, x_right, y_top, y_bottom, W, axis_color, text_rgb, tick_font, axis_w=axis_w)

    if x_label:
        raw_x = x_label if len(x_label) <= 44 else x_label[:43] + "…"
        tw, th = _text_size(draw, raw_x, title_font)
        draw.text((int((x_left + x_right) / 2 - tw / 2), int(H - th - 12)), raw_x, font=title_font, fill=(*text_rgb, 245))
    if y_label:
        _render_y_label(base, y_label, title_font, text_rgb, y_top, y_bottom)
        draw = ImageDraw.Draw(base)

    if legend_items:
        _draw_legend_pill(
            draw,
            [(hex_to_rgb(c), lbl) for c, lbl in legend_items],
            int(x_right),
            int(y_top),
            tick_font,
            tick_px,
            bg,
            border_rgb,
            text_rgb,
        )

    return base.convert("RGB").resize((w, h), Image.Resampling.BILINEAR)
