"""Cross-run plot widgets (Parallel Coordinates, Scatter, PCA) rendered with plotext Braille graphics."""

from __future__ import annotations

import re
from dataclasses import replace
from pathlib import Path
from typing import Any, Sequence, TypeVar

from rich.align import Align
from rich.console import RenderableType
from rich.text import Text
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.css.query import NoMatches
from textual.message import Message
from textual.widget import Widget
from textual.widgets import Static

from ..api.models import RunSnapshot
from ..charts import ChartSpec
from ..crossplots import (
    WALLTIME_FIELD,
    ParallelCoordsData,
    PCAData,
    ScatterData,
    axis_display_label,
    compute_parallel_coords,
    compute_pca,
    compute_scatter,
    field_labels,
    field_short_name,
    fmt_tick,
    gradient_hex,
    gradient_rgb,
    stagger_headers,
)
from ..palette import hex_to_rgb
from ..parallel_hires import render_parallel_coords_pil, render_pca_pil, render_scatter_pil
from ..plain import plain_title
from .chart_viewer import ChartViewerScreen
from .chart_widgets import (
    LONE_POINT_MARKER,
    NOTE_HEIGHT,
    CachedPlotextPlot,
    ChartBase,
    _NAV_BINDINGS,
    apply_axis_options,
    is_dark,
    note_renderable,
    plot_note,
)
from .hires_mixin import HiresMixin
from .image_viewer import ZoomableImage

CROSS_PLOT_HEIGHT = 23
SCATTER_HIRES_HEIGHT = 26
PARALLEL_HEIGHT = 24
PARALLEL_HIRES_HEIGHT = 28
ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
SCATTER_DOT_LIMIT = 80  # use large ● dots up to this count, braille dots above
REGRESSION_COLOR_DARK = "#f8f9fa"
REGRESSION_COLOR_LIGHT = "#1a1a1a"
PARETO_COLOR_DARK = "#ff5f87"
PARETO_COLOR_LIGHT = "#c2185b"
_W = TypeVar("_W", bound=Widget)


def render_gradient_bar(
    lo: float,
    hi: float,
    higher_is_better: bool,
    label: str,
    dark: bool = True,
    width: int = 24,
) -> Text:
    """One-line Viridis legend bar ordered bad (left) -> good (right)."""
    bad_val = fmt_tick(lo if higher_is_better else hi)
    good_val = fmt_tick(hi if higher_is_better else lo)
    direction = "↑ higher is better" if higher_is_better else "↓ lower is better"
    out = Text(no_wrap=True, overflow="ellipsis")
    out.append(f"{label}: ", style="bold")
    out.append(f"{bad_val} ", style="dim")
    for i in range(max(width, 4)):
        t = i / max(width - 1, 1)
        out.append("█", style=gradient_hex(t, dark))
    out.append(f" {good_val} ", style="dim")
    out.append(f"({direction})", style="dim")
    return out


def render_vertical_colorbar(higher_is_better: bool, height: int = 18, dark: bool = True) -> Text:
    """Vertical Viridis colorbar placed on the right of Parallel Coordinates plots."""
    rows = max(4, height)
    top_lbl = "best" if higher_is_better else "worst"
    bot_lbl = "worst" if higher_is_better else "best"
    out = Text(no_wrap=True)
    for r in range(rows):
        if r:
            out.append("\n")
        y_norm = 1.0 - r / max(rows - 1, 1)
        t = y_norm if higher_is_better else (1.0 - y_norm)
        out.append("█", style=gradient_hex(t, dark))
        if r == 0:
            out.append(f" {top_lbl}", style="dim")
        elif r == rows - 1:
            out.append(f" {bot_lbl}", style="dim")
    return out


class _AxisHeaderPlot(CachedPlotextPlot):
    """CachedPlotextPlot that records the inner canvas columns matching its x-limits after layout."""

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self.on_rendered_cols = None


class CrossRunUnavailableView(ChartBase, Widget):
    """Placeholder shown in single-run ChartsPane when a shared project layout contains a cross-run chart."""

    can_focus = True
    BINDINGS = [*_NAV_BINDINGS]
    DEFAULT_CSS = """
    CrossRunUnavailableView { height: 5; border: round $primary; margin-bottom: 1; }
    CrossRunUnavailableView:focus { border: round $accent; }
    """

    def __init__(self, spec: ChartSpec, index: int) -> None:
        super().__init__()
        self._init_chart(spec, index)
        self.styles.height = NOTE_HEIGHT

    def render(self) -> RenderableType:
        return note_renderable("Cross-run plot — compare runs to view.")


class _CrossPlotBase(ChartBase, Vertical):
    """Shared chrome for Parallel Coordinates, Scatter, and PCA widgets."""

    can_focus = True
    BINDINGS = [Binding("enter", "open_chart", "Open plot"), *_NAV_BINDINGS]

    class SpecChanged(Message):
        """Posted when the user toggles a view setting (e.g. high-res) that should persist."""

        def __init__(self, view: "_CrossPlotBase", spec: ChartSpec) -> None:
            super().__init__()
            self.view = view
            self.spec = spec

    def __init__(self, spec: ChartSpec, index: int, *, full_screen: bool = False) -> None:
        super().__init__()
        self._init_chart(spec, index)
        self.full_screen = full_screen
        self.snapshots: list[RunSnapshot] | None = None
        self.note: str | None = None
        self.error = ""
        self._ready_data = False
        self._did_mount = False
        self._pending_snapshots: list[RunSnapshot] | None = None
        self._pending_unavailable: str | None = None
        if full_screen:
            self.can_focus = False
            self.add_class("viewer-full")

    def on_mount(self) -> None:
        self._did_mount = True
        if self._pending_snapshots is not None:
            snaps = self._pending_snapshots
            self._pending_snapshots = None
            self._pending_unavailable = None
            self.show(snaps)
        elif self._pending_unavailable is not None:
            message = self._pending_unavailable
            self._pending_unavailable = None
            self._set_unavailable_widgets(message)

    def _is_live(self) -> bool:
        return (
            self.is_attached
            and (self.is_mounted or self._did_mount)
            and not getattr(self, "_closing", False)
            and not getattr(self, "_pruning", False)
        )

    def _child(self, selector: str, expect_type: type[_W]) -> _W | None:
        if not self._is_live():
            return None
        try:
            return self.query_one(selector, expect_type)
        except NoMatches:
            return None

    def check_action(self, action: str, parameters: tuple) -> bool | None:
        if action == "open_chart":
            return not self.full_screen and self._ready_data and self.note is None and not self.error
        if action == "toggle_hires":
            return not self.full_screen and self.note is None and not self.error
        return True

    def _refresh_focus_bindings(self) -> None:
        if self._is_live() and self.has_focus_within:
            self.refresh_bindings()

    def _set_unavailable_widgets(self, message: str) -> None:
        if getattr(self, "_closing", False) or getattr(self, "_pruning", False):
            return
        if not (self.is_mounted or self._did_mount):
            self._pending_unavailable = message
            self._pending_snapshots = None
            return
        msg = self._child("#note", Static)
        if msg is None:
            return
        self.note, self.error, self._ready_data = message, "", False
        if not self.full_screen:
            self.styles.height = NOTE_HEIGHT
        self.border_subtitle = ""
        for child_id in ("#axis-hdr", "#plot", "#pc-body", "#pc-plot-row", "#right-cbar", "#grad-bar", "#hires-area"):
            for w in self.query(child_id):
                w.display = False
        msg.display = True
        msg.update(note_renderable(message))
        self._refresh_focus_bindings()

    def _show_plot_widgets(self, height: int) -> None:
        if not self._is_live():
            return
        self.note, self.error = None, ""
        if not self.full_screen:
            self.styles.height = height
        for w in self.query("#note"):
            w.display = False
        for child_id in ("#pc-body", "#pc-plot-row", "#axis-hdr", "#plot", "#right-cbar"):
            for w in self.query(child_id):
                w.display = True

    def show_unavailable(self, message: str) -> None:
        if not getattr(self, "_closing", False) and not getattr(self, "_pruning", False):
            self._set_unavailable_widgets(message)

    def fail(self, message: str) -> None:
        if not getattr(self, "_closing", False) and not getattr(self, "_pruning", False):
            self._set_unavailable_widgets(f"Error: {message}")

    def show(self, snapshots: Sequence[RunSnapshot]) -> None:
        raise NotImplementedError

    def _make_fullscreen(self) -> "_CrossPlotBase":
        raise NotImplementedError

    def action_open_chart(self) -> None:
        if self.full_screen or not self._ready_data or self.snapshots is None or self.note is not None or self.error:
            return
        full = self._make_fullscreen()
        snaps = list(self.snapshots)
        self.app.push_screen(
            ChartViewerScreen(full, title=self.spec.title, populate=lambda: full.show(snaps))
        )


def _axis_cols_from_plot(plot: CachedPlotextPlot, n_axes: int, width: int, height: int = 16) -> list[int]:
    """Compute horizontal character columns for equally spaced axes `0..n_axes-1`."""
    if n_axes <= 0:
        return []
    if n_axes == 1:
        return [max(0, width // 2)]
    left, right = 1, max(1, width - 2)
    try:
        h = max(6, height or plot.size.height or 14)
        plot._plot.plotsize(width, h)
        plot._plot._set_size(width, h)
        built = plot.plt.build()
        for line in ANSI_RE.sub("", built).splitlines():
            if "┌" in line and "┐" in line:
                left = line.index("┌") + 1
                right = line.index("┐") - 1
                break
            if "└" in line and "┘" in line:
                left = line.index("└") + 1
                right = line.index("┘") - 1
                break
    except Exception:
        pass
    span = max(1, right - left)
    total_x = float(n_axes - 1) + 0.16  # matches plt.xlim(-0.08, n_axes - 1 + 0.08)
    return [left + round(span * (k + 0.08) / total_x) for k in range(n_axes)]


class ParallelCoordsView(HiresMixin, _CrossPlotBase):
    """Parallel coordinates plot: equally spaced vertical parameter axes, right-most score axis
    colored with a Viridis bad-to-good gradient, and one polyline per run (best drawn on top).
    Press `h` to toggle high-resolution Pillow image rendering with rotated axis titles."""

    BINDINGS = [
        Binding("enter", "open_chart", "Open plot"),
        Binding("h", "toggle_hires", "High-res"),
        *_NAV_BINDINGS,
    ]
    DEFAULT_CSS = """
    ParallelCoordsView { height: 24; border: round $primary; margin-bottom: 1; }
    ParallelCoordsView:focus { border: round $accent; }
    ParallelCoordsView #pc-body { height: 1fr; }
    ParallelCoordsView #pc-plot-row { height: 1fr; }
    ParallelCoordsView #axis-hdr { height: auto; padding: 0; }
    ParallelCoordsView #plot { width: 1fr; height: 1fr; }
    ParallelCoordsView #right-cbar { width: auto; height: 1fr; padding: 0 1; content-align: left middle; }
    ParallelCoordsView #hires-area { height: 1fr; display: none; align: center middle; }
    ParallelCoordsView #grad-bar { height: 1; display: none; padding: 0 1; }
    ParallelCoordsView #note { height: 1fr; display: none; }
    """

    def __init__(self, spec: ChartSpec, index: int, *, full_screen: bool = False) -> None:
        super().__init__(spec, index, full_screen=full_screen)
        self._init_hires()
        self.data: ParallelCoordsData | None = None
        self._last_hdr_size: tuple[int, int] = (0, 0)
        self._hdr_refresh_queued = False

    def compose(self) -> ComposeResult:
        with Vertical(id="pc-body"):
            yield Static("", id="axis-hdr")
            with Horizontal(id="pc-plot-row"):
                yield CachedPlotextPlot(id="plot")
                yield Static("", id="right-cbar")
        with Vertical(id="hires-area"):
            yield ZoomableImage(interactive=False, id="hires-img")
        yield Static("", id="grad-bar")
        yield Static("", id="note")

    def _hires_active(self) -> bool:
        return bool(self.spec.hires and self.data is not None and self.note is None and not self.error)

    def _hires_payload(self) -> Any:
        return (self.data, self.spec.opts.font_size) if self.data is not None else None

    def _hires_render_pil(self, payload: Any, width_px: int, height_px: int, dark: bool, bg_rgb, *, cell_h: float = 20.0):
        data, font_size = payload
        return render_parallel_coords_pil(
            data, width_px, height_px, font_size=font_size, cell_h=cell_h, dark=dark, bg_rgb=bg_rgb
        )

    def _hires_on_error(self, message: str) -> None:
        self._set_unavailable_widgets(message)

    def _make_fullscreen(self) -> "_CrossPlotBase":
        return ParallelCoordsView(self.spec, 0, full_screen=True)

    def toggle_state(self, action: str) -> bool | None:
        return bool(self.spec.hires) if action == "toggle_hires" else None

    def action_toggle_hires(self) -> None:
        if self.full_screen:
            return
        self.spec = replace(self.spec, hires=not self.spec.hires)
        self.refresh_bindings()
        if self.snapshots is not None:
            self.show(self.snapshots)
        self.post_message(self.SpecChanged(self, self.spec))

    def action_open_chart(self) -> None:
        if self.full_screen or not self._ready_data or self.snapshots is None or self.note is not None or self.error:
            return
        if self.spec.hires and self._open_hires_viewer(self.spec.title, str(self.border_subtitle or "")):
            return
        full = self._make_fullscreen()
        snaps = list(self.snapshots)
        self.app.push_screen(
            ChartViewerScreen(full, title=self.spec.title, populate=lambda: full.show(snaps))
        )

    def _update_header(self) -> None:
        self._hdr_refresh_queued = False
        if self.data is None or self.spec.hires or not self._is_live():
            return
        hdr = self._child("#axis-hdr", Static)
        plot = self._child("#plot", CachedPlotextPlot)
        if hdr is None or plot is None:
            return
        self._last_hdr_size = (plot.size.width, plot.size.height)
        width = max(plot.size.width or self.content_size.width or 80, 20)
        height = plot.size.height or max(6, PARALLEL_HEIGHT - 7)
        n = len(self.data.axes)
        cols = _axis_cols_from_plot(plot, n, width, height)
        labels = [f"{a.label}*" if a.is_log else a.label for a in self.data.axes]
        lines = stagger_headers(labels, cols, width)
        # Add a dim max-value row right above the vertical axes.
        max_row = [" "] * max(width, max(cols, default=0) + 1)
        for ax, col in zip(self.data.axes, cols):
            txt = ax.top_label
            if len(txt) > 10:
                txt = txt[:9] + "…"
            start = max(0, min(len(max_row) - len(txt), col - len(txt) // 2))
            for i, ch in enumerate(txt):
                max_row[start + i] = ch
        text = Text(no_wrap=True, overflow="crop")
        for i, line in enumerate(lines):
            if i:
                text.append("\n")
            text.append(line, style="bold" if i == 0 else "")
        if lines:
            text.append("\n")
        text.append("".join(max_row), style="dim")
        hdr.update(text)
        right_cbar = self._child("#right-cbar", Static)
        if right_cbar is not None:
            cbar_h = max(6, height - 3)
            right_cbar.update(render_vertical_colorbar(self.data.higher_is_better, height=cbar_h, dark=is_dark(self)))

    def on_resize(self) -> None:
        if self.data is None or not self._is_live():
            return
        if self._handle_hires_resize():
            return
        plot = self._child("#plot", CachedPlotextPlot)
        if plot is None:
            return
        cur_size = (plot.size.width, plot.size.height)
        if cur_size[0] and cur_size != self._last_hdr_size:
            self._update_header()

    def show(self, snapshots: Sequence[RunSnapshot]) -> None:
        if getattr(self, "_closing", False) or getattr(self, "_pruning", False):
            return
        if not (self.is_mounted or self._did_mount):
            self._pending_snapshots = list(snapshots)
            self._pending_unavailable = None
            return
        if not self._is_live():
            return
        self.snapshots = list(snapshots)
        axes = (*self.spec.more, self.spec.y)
        dark = is_dark(self)
        data = compute_parallel_coords(
            snapshots,
            axes,
            log_axes=self.spec.log_axes,
            higher_is_better=self.spec.higher_is_better,
            dark=dark,
        )
        if data is None:
            self._stop_hires_resize_timer()
            self.data = None
            self._set_unavailable_widgets("No runs have a finite value for the score axis.")
            return
        note = self._child("#note", Static)
        pc_body = self._child("#pc-body", Vertical)
        hdr = self._child("#axis-hdr", Static)
        plot = self._child("#plot", CachedPlotextPlot)
        right_cbar = self._child("#right-cbar", Static)
        grad_bar = self._child("#grad-bar", Static)
        hires_area = self._child("#hires-area", Vertical)
        if note is None or pc_body is None or hdr is None or plot is None or right_cbar is None or grad_bar is None or hires_area is None:
            return
        self.data = data
        self._ready_data = True
        parts = [f"{data.shown_runs} of {data.total_runs} runs"]
        if any(a.is_log for a in data.axes):
            parts.append("* log scale")
        if data.log_dropped:
            parts.append(f"{data.log_dropped} non-positive skipped on log axis")
        if self.spec.hires:
            parts.append("high-res")
        self.border_subtitle = plain_title("  ·  ".join(parts))

        if self.spec.hires:
            self.note, self.error = None, ""
            if not self.full_screen:
                self.styles.height = PARALLEL_HIRES_HEIGHT
            note.display = False
            pc_body.display = False
            hdr.display = False
            plot.display = False
            right_cbar.display = False
            grad_bar.display = False
            hires_area.display = True
            self._last_hires_req = None
            self._schedule_hires_render()
            self._refresh_focus_bindings()
            return

        self._stop_hires_resize_timer()
        self._show_plot_widgets(PARALLEL_HEIGHT)
        hires_area.display = False
        grad_bar.display = False
        plt = plot.plt
        plt.clear_figure()
        n = len(data.axes)
        # Draw subtle vertical axis lines first.
        axis_line_color = (95, 95, 110) if dark else (150, 150, 165)
        for k in range(n - 1):
            plt.plot([float(k), float(k)], [0.0, 1.0], color=axis_line_color, marker="braille")
        # Draw the right-most score axis as a vertical bad-to-good gradient oriented to `higher_is_better`.
        score_x = float(n - 1)
        grad_steps = 12
        for s in range(grad_steps):
            y0 = s / grad_steps
            y1 = (s + 1) / grad_steps
            y_mid = (y0 + y1) / 2.0
            t = y_mid if data.higher_is_better else (1.0 - y_mid)
            plt.plot([score_x, score_x], [y0, y1], color=gradient_rgb(t, dark), marker="braille")
        # Draw runs worst -> best so best runs sit on top.
        for run in data.runs:
            rgb = hex_to_rgb(run.color)
            for seg in run.segments:
                xs = [p[0] for p in seg]
                ys = [p[1] for p in seg]
                if len(seg) == 1:
                    plt.scatter(xs, ys, marker=LONE_POINT_MARKER, color=rgb)
                else:
                    plt.plot(xs, ys, marker="braille", color=rgb)
        plt.yticks([])
        bot_labels = [ax.bottom_label if len(ax.bottom_label) <= 10 else ax.bottom_label[:9] + "…" for ax in data.axes]
        plt.xticks([float(k) for k in range(n)], bot_labels)
        plt.xlim(-0.08, float(n - 1) + 0.08)
        plt.ylim(-0.04, 1.04)
        plot._invalidate_plot()
        plot.refresh()

        cbar_h = max(6, (plot.size.height or (PARALLEL_HEIGHT - 7)) - 3)
        right_cbar.display = True
        right_cbar.update(render_vertical_colorbar(data.higher_is_better, height=cbar_h, dark=dark))
        self._last_hdr_size = (0, 0)
        if not self._hdr_refresh_queued:
            self._hdr_refresh_queued = True
            self.call_after_refresh(self._update_header)
        self._refresh_focus_bindings()


class ScatterPlotView(HiresMixin, _CrossPlotBase):
    """Scatter plot across runs with optional OLS regression line (R²), running min/max Pareto
    staircase, single / per-run / metric-gradient dot coloring, and optional high-res rendering (`h`)."""

    BINDINGS = [
        Binding("enter", "open_chart", "Open plot"),
        Binding("h", "toggle_hires", "High-res"),
        *_NAV_BINDINGS,
    ]
    DEFAULT_CSS = """
    ScatterPlotView { height: 23; border: round $primary; margin-bottom: 1; }
    ScatterPlotView:focus { border: round $accent; }
    ScatterPlotView #plot { height: 1fr; }
    ScatterPlotView #hires-area { height: 1fr; display: none; align: center middle; }
    ScatterPlotView #grad-bar { height: 1; width: 1fr; margin-top: 1; padding: 0 1; content-align: center middle; text-align: center; display: none; }
    ScatterPlotView #note { height: 1fr; display: none; }
    """

    def __init__(self, spec: ChartSpec, index: int, *, full_screen: bool = False) -> None:
        super().__init__(spec, index, full_screen=full_screen)
        self._init_hires()
        self.data: ScatterData | None = None
        self._axis_labels = ("", "")
        self._color_label = ""

    def compose(self) -> ComposeResult:
        yield CachedPlotextPlot(id="plot")
        with Vertical(id="hires-area"):
            yield ZoomableImage(interactive=False, id="hires-img")
        yield Static("", id="grad-bar")
        yield Static("", id="note")

    def _hires_active(self) -> bool:
        return bool(self.spec.hires and self.data is not None and self.note is None and not self.error)

    def _hires_payload(self) -> Any:
        if self.data is None:
            return None
        return (self.data, self._axis_labels[0], self._axis_labels[1], self.spec.opts, self._color_label)

    def _hires_render_pil(self, payload: Any, width_px: int, height_px: int, dark: bool, bg_rgb, *, cell_h: float = 20.0):
        data, x_lbl, y_lbl, opts, color_lbl = payload
        return render_scatter_pil(
            data, x_lbl, y_lbl, opts, width_px, height_px,
            color_label=color_lbl, cell_h=cell_h, dark=dark, bg_rgb=bg_rgb,
        )

    def _hires_on_error(self, message: str) -> None:
        self._set_unavailable_widgets(message)

    def _make_fullscreen(self) -> "_CrossPlotBase":
        return ScatterPlotView(self.spec, 0, full_screen=True)

    def toggle_state(self, action: str) -> bool | None:
        return bool(self.spec.hires) if action == "toggle_hires" else None

    def action_toggle_hires(self) -> None:
        if self.full_screen:
            return
        self.spec = replace(self.spec, hires=not self.spec.hires)
        self.refresh_bindings()
        if self.snapshots is not None:
            self.show(self.snapshots)
        self.post_message(self.SpecChanged(self, self.spec))

    def action_open_chart(self) -> None:
        if self.full_screen or not self._ready_data or self.snapshots is None or self.note is not None or self.error:
            return
        if self.spec.hires and self._open_hires_viewer(self.spec.title, str(self.border_subtitle or "")):
            return
        full = self._make_fullscreen()
        snaps = list(self.snapshots)
        self.app.push_screen(
            ChartViewerScreen(full, title=self.spec.title, populate=lambda: full.show(snaps))
        )

    def on_resize(self) -> None:
        self._handle_hires_resize()

    def show(self, snapshots: Sequence[RunSnapshot]) -> None:
        if getattr(self, "_closing", False) or getattr(self, "_pruning", False):
            return
        if not (self.is_mounted or self._did_mount):
            self._pending_snapshots = list(snapshots)
            self._pending_unavailable = None
            return
        if not self._is_live():
            return
        self.snapshots = list(snapshots)
        spec = self.spec
        dark = is_dark(self)
        color_by = spec.color_by or spec.y
        data = compute_scatter(
            snapshots,
            spec.x,
            spec.y,
            spec.opts,
            color_mode=spec.color_mode,
            color_by=color_by,
            higher_is_better=spec.higher_is_better,
            regression=spec.regression,
            pareto=spec.pareto,
            dark=dark,
        )
        if data is None:
            self._reset_hires_state()
            self.data = None
            self._set_unavailable_widgets("No runs have finite values for both axes.")
            return
        note = self._child("#note", Static)
        plot = self._child("#plot", CachedPlotextPlot)
        grad_bar = self._child("#grad-bar", Static)
        hires_area = self._child("#hires-area", Vertical)
        if note is None or plot is None or grad_bar is None or hires_area is None:
            return
        x_lbl, y_lbl = axis_display_label(spec.x), axis_display_label(spec.y)
        if x_lbl == y_lbl:
            x_lbl, y_lbl = field_labels((spec.x, spec.y), short=True)
        x_lbl = spec.opts.xlabel or x_lbl
        y_lbl = spec.opts.ylabel or y_lbl
        self._axis_labels = (x_lbl, y_lbl)
        self._color_label = field_short_name(color_by) if data.color_mode == "metric" else ""
        self.data = data
        self._ready_data = True

        parts = [f"{data.shown_runs} of {data.total_runs} runs"]
        if data.regression is not None:
            parts.append(f"R² = {data.regression.r_squared:.3f}")
        if data.pareto_mode in ("max", "min"):
            parts.append(f"Pareto {data.pareto_mode}")
        if data.color_mode == "run":
            parts.append("color: per run")
        if spec.hires:
            parts.append("high-res")
        subtitle = "  ·  ".join(parts) + plot_note(spec.opts, data.log_dropped)
        self.border_subtitle = plain_title(subtitle)

        if spec.hires:
            self.note, self.error = None, ""
            if not self.full_screen:
                self.styles.height = SCATTER_HIRES_HEIGHT
            note.display = False
            plot.display = False
            grad_bar.display = False
            hires_area.display = True
            self._last_hires_req = None
            self._schedule_hires_render()
            self._refresh_focus_bindings()
            return

        self._reset_hires_state()
        self._show_plot_widgets(CROSS_PLOT_HEIGHT)
        hires_area.display = False

        plt = plot.plt
        plt.clear_figure()
        marker = LONE_POINT_MARKER if len(data.points) <= SCATTER_DOT_LIMIT else "•"
        # Group by color in worst->best order (for metric coloring) to keep plotext fast.
        grouped: list[tuple[str, list[float], list[float]]] = []
        by_color: dict[str, tuple[list[float], list[float]]] = {}
        for pt in data.points:
            if pt.color not in by_color:
                xs: list[float] = []
                ys: list[float] = []
                by_color[pt.color] = (xs, ys)
                grouped.append((pt.color, xs, ys))
            by_color[pt.color][0].append(pt.x)
            by_color[pt.color][1].append(pt.y)
        for color, xs, ys in grouped:
            plt.scatter(xs, ys, marker=marker, color=hex_to_rgb(color))

        overlay_xs: list[float] = []
        overlay_ys: list[float] = []
        if data.regression is not None:
            rx = [p[0] for p in data.regression.line]
            ry = [p[1] for p in data.regression.line]
            reg_color = REGRESSION_COLOR_DARK if dark else REGRESSION_COLOR_LIGHT
            plt.plot(rx, ry, marker="braille", color=hex_to_rgb(reg_color), label=f"OLS (R²={data.regression.r_squared:.3f})")
            overlay_xs.extend(rx)
            overlay_ys.extend(ry)
        if data.pareto_line:
            px = [p[0] for p in data.pareto_line]
            py = [p[1] for p in data.pareto_line]
            par_color = PARETO_COLOR_DARK if dark else PARETO_COLOR_LIGHT
            plt.plot(px, py, marker="braille", color=hex_to_rgb(par_color), label=f"Pareto {data.pareto_mode}")
            overlay_xs.extend(px)
            overlay_ys.extend(py)

        plt.xlabel(x_lbl)
        plot.y_axis_title = y_lbl
        all_xs = [p.x for p in data.points] + overlay_xs
        all_ys = [p.y for p in data.points] + overlay_ys
        apply_axis_options(plt, spec.opts, all_ys, all_xs)
        if data.x_ticks:
            plt.xticks([t for t, _ in data.x_ticks], [lbl for _, lbl in data.x_ticks])
            if data.x_categorical and spec.opts.xmin is None and spec.opts.xmax is None:
                plt.xlim(-0.25, float(len(data.x_ticks) - 1) + 0.25)
        if data.y_ticks:
            plt.yticks([t for t, _ in data.y_ticks], [lbl for _, lbl in data.y_ticks])
        plot._invalidate_plot()
        plot.refresh()

        if data.color_mode == "metric" and data.color_lo is not None and data.color_hi is not None:
            grad_bar.display = True
            grad_bar.update(
                Align.center(
                    render_gradient_bar(
                        data.color_lo,
                        data.color_hi,
                        data.higher_is_better,
                        self._color_label,
                        dark=dark,
                    )
                )
            )
        else:
            grad_bar.display = False

        self._refresh_focus_bindings()


class PCAPlotView(HiresMixin, _CrossPlotBase):
    """2D PCA projection of selected parameters colored by an objective metric.
    Press `h` to toggle high-resolution Pillow image rendering."""

    BINDINGS = [
        Binding("enter", "open_chart", "Open plot"),
        Binding("h", "toggle_hires", "High-res"),
        *_NAV_BINDINGS,
    ]
    DEFAULT_CSS = """
    PCAPlotView { height: 23; border: round $primary; margin-bottom: 1; }
    PCAPlotView:focus { border: round $accent; }
    PCAPlotView #plot { height: 1fr; }
    PCAPlotView #hires-area { height: 1fr; display: none; align: center middle; }
    PCAPlotView #grad-bar { height: 1; width: 1fr; margin-top: 1; padding: 0 1; content-align: center middle; text-align: center; }
    PCAPlotView #note { height: 1fr; display: none; }
    """

    def __init__(self, spec: ChartSpec, index: int, *, full_screen: bool = False) -> None:
        super().__init__(spec, index, full_screen=full_screen)
        self._init_hires()
        self.data: PCAData | None = None
        self._axis_labels = ("", "")
        self._color_label = ""

    def compose(self) -> ComposeResult:
        yield CachedPlotextPlot(id="plot")
        with Vertical(id="hires-area"):
            yield ZoomableImage(interactive=False, id="hires-img")
        yield Static("", id="grad-bar")
        yield Static("", id="note")

    def _hires_active(self) -> bool:
        return bool(self.spec.hires and self.data is not None and self.note is None and not self.error)

    def _hires_payload(self) -> Any:
        if self.data is None:
            return None
        return (self.data, self._axis_labels[0], self._axis_labels[1], self.spec.opts, self._color_label)

    def _hires_render_pil(self, payload: Any, width_px: int, height_px: int, dark: bool, bg_rgb, *, cell_h: float = 20.0):
        data, x_lbl, y_lbl, opts, color_lbl = payload
        return render_pca_pil(
            data, x_lbl, y_lbl, opts, width_px, height_px,
            color_label=color_lbl, cell_h=cell_h, dark=dark, bg_rgb=bg_rgb,
        )

    def _hires_on_error(self, message: str) -> None:
        self._set_unavailable_widgets(message)

    def _make_fullscreen(self) -> "_CrossPlotBase":
        return PCAPlotView(self.spec, 0, full_screen=True)

    def toggle_state(self, action: str) -> bool | None:
        return bool(self.spec.hires) if action == "toggle_hires" else None

    def action_toggle_hires(self) -> None:
        if self.full_screen:
            return
        self.spec = replace(self.spec, hires=not self.spec.hires)
        self.refresh_bindings()
        if self.snapshots is not None:
            self.show(self.snapshots)
        self.post_message(self.SpecChanged(self, self.spec))

    def action_open_chart(self) -> None:
        if self.full_screen or not self._ready_data or self.snapshots is None or self.note is not None or self.error:
            return
        if self.spec.hires and self._open_hires_viewer(self.spec.title, str(self.border_subtitle or "")):
            return
        full = self._make_fullscreen()
        snaps = list(self.snapshots)
        self.app.push_screen(
            ChartViewerScreen(full, title=self.spec.title, populate=lambda: full.show(snaps))
        )

    def on_resize(self) -> None:
        self._handle_hires_resize()

    def show(self, snapshots: Sequence[RunSnapshot]) -> None:
        if getattr(self, "_closing", False) or getattr(self, "_pruning", False):
            return
        if not (self.is_mounted or self._did_mount):
            self._pending_snapshots = list(snapshots)
            self._pending_unavailable = None
            return
        if not self._is_live():
            return
        self.snapshots = list(snapshots)
        spec = self.spec
        dark = is_dark(self)
        data = compute_pca(
            snapshots,
            spec.more,
            spec.y,
            higher_is_better=spec.higher_is_better,
            standardize=spec.standardize,
            dark=dark,
        )
        if data is None:
            self._reset_hires_state()
            self.data = None
            self._set_unavailable_widgets("Need at least 2 complete runs with all selected parameters and objective.")
            return
        note = self._child("#note", Static)
        plot = self._child("#plot", CachedPlotextPlot)
        grad_bar = self._child("#grad-bar", Static)
        hires_area = self._child("#hires-area", Vertical)
        if note is None or plot is None or grad_bar is None or hires_area is None:
            return
        x_lbl = spec.opts.xlabel or f"PC1 ({data.explained_pct[0]:.1f}%)"
        y_lbl = spec.opts.ylabel or f"PC2 ({data.explained_pct[1]:.1f}%)"
        self._axis_labels = (x_lbl, y_lbl)
        self._color_label = field_short_name(spec.y)
        self.data = data
        self._ready_data = True

        mode = "standardized" if data.standardized else "raw"
        parts = [
            f"{data.shown_runs} of {data.total_runs} runs",
            f"{len(spec.more)} params ({mode})",
        ]
        if data.n_features != len(spec.more):
            parts.append(f"{data.n_features} encoded dims")
        if spec.hires:
            parts.append("high-res")
        self.border_subtitle = plain_title("  ·  ".join(parts))

        if spec.hires:
            self.note, self.error = None, ""
            if not self.full_screen:
                self.styles.height = SCATTER_HIRES_HEIGHT
            note.display = False
            plot.display = False
            grad_bar.display = False
            hires_area.display = True
            self._last_hires_req = None
            self._schedule_hires_render()
            self._refresh_focus_bindings()
            return

        self._reset_hires_state()
        self._show_plot_widgets(CROSS_PLOT_HEIGHT)
        hires_area.display = False

        plt = plot.plt
        plt.clear_figure()
        marker = LONE_POINT_MARKER if len(data.points) <= SCATTER_DOT_LIMIT else "•"
        for pt in data.points:
            plt.scatter([pt.pc1], [pt.pc2], marker=marker, color=hex_to_rgb(pt.color))
        plt.xlabel(x_lbl)
        plot.y_axis_title = y_lbl
        plt.grid(spec.opts.grid, spec.opts.grid)
        plot._invalidate_plot()
        plot.refresh()

        grad_bar.display = True
        grad_bar.update(
            Align.center(
                render_gradient_bar(
                    data.objective_lo,
                    data.objective_hi,
                    data.higher_is_better,
                    self._color_label,
                    dark=dark,
                )
            )
        )
        self._refresh_focus_bindings()


def make_cross_chart_widget(spec: ChartSpec, index: int) -> _CrossPlotBase:
    from ..charts import PARALLEL, PCA

    if spec.kind == PARALLEL:
        return ParallelCoordsView(spec, index)
    if spec.kind == PCA:
        return PCAPlotView(spec, index)
    return ScatterPlotView(spec, index)
