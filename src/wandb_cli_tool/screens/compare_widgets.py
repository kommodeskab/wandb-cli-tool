"""Charts that compare runs: every run has its own color (its slot in the comparison, shown in the
legend at the top of the screen). A plot overlays one metric's curves; a bar chart draws a group of
bars (one per run) for each metric. A plot whose runs all logged a single value is drawn as bars."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Mapping, Sequence

from rich.align import Align
from rich.console import RenderableType
from rich.text import Text
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.message import Message
from textual.widget import Widget
from textual.widgets import DataTable, Static
from textual_plotext import PlotextPlot

from ..barchart import layout_bars
from ..charts import WALL_TIME, axis_label
from ..compare import MAX_COMPARE_ROWS, CompareChart, latest, merge_tables, nearest_step, union_steps
from ..images import IMAGE_ERRORS, ImageSeries, ImageStep, StepCursor
from ..imageview import ImageViewport
from ..palette import series_color
from ..plain import plain, plain_title
from ..series import Point, downsample_points, prepare_points
from ..tables import TableData
from .chart_widgets import (
    CHART_CLASS, DEBOUNCE, FULL_PLOT_MAX_POINTS, HIRES_PLOT_MAX_POINTS, NOTE_HEIGHT, PLOT_HEIGHT,
    PLOT_HIRES_HEIGHT, PLOT_MAX_POINTS, CachedPlotextPlot, StepSlider, _NAV_BINDINGS,
    apply_axis_options, is_dark, note_renderable, draw_value_lines, plot_note, plot_series,
    table_height,
)
from .audio_widgets import AudioPlayerView, play_label, toggle_playback
from .chart_viewer import ChartViewerScreen
from .hires_mixin import HiresMixin
from .image_viewer import ImageViewerScreen, ZoomableImage

Group = tuple[str, Sequence["float | None"]]  # a metric and its value in each run (None = no value)


def render_grouped_bars(
    groups: Sequence[Group], colors: Sequence[str], width: int, low: float | None = None, high: float | None = None
) -> Text:
    """One bar per run for each group, all on one scale. Each bar wears its run's color; the group's
    name is written beside its first bar and groups are separated by a blank line."""
    items = [(name if i == 0 else "", value) for name, values in groups for i, value in enumerate(values)]
    layout = layout_bars(items, width, low, high)
    lines: list[Text] = []
    row_index = 0
    for g, (_name, values) in enumerate(groups):
        if g:
            lines.append(Text())  # a blank line between groups
        for i in range(len(values)):
            row = layout.rows[row_index]
            row_index += 1
            line = Text(no_wrap=True, overflow="crop")
            line.append(row.name + "  ")
            line.append(" " * (layout.negative_width - len(row.negative)))
            line.append(row.negative, style=colors[i])
            if layout.negative_width:
                line.append("│", style="dim")
            line.append(row.positive, style=colors[i])
            line.append(" " * (layout.positive_width - len(row.positive)))
            line.append("  " + row.figure)
            lines.append(line)
    return Text("\n").join(lines)


def grouped_bars_height(groups: Sequence[Group]) -> int:
    return sum(len(values) for _, values in groups) + max(len(groups) - 1, 0) + 2  # + border


class CompareBase:
    """What the comparison charts share: the chart description, a position, a title."""

    chart: CompareChart
    index: int

    def _init_compare(self, chart: CompareChart, index: int, run_labels: Sequence[str]) -> None:
        self.chart = chart
        self.index = index  # position among the drawn charts (focus order)
        self.spec = chart.source  # the layout chart this belongs to ...
        self.layout_index = chart.index  # ... and its position in the layout's panel
        self.run_labels = list(run_labels)
        self.add_class(CHART_CLASS)  # type: ignore[attr-defined]
        self.border_title = plain_title(chart.title)  # type: ignore[attr-defined]
        if chart.subtitle:
            self.border_subtitle = plain_title(f"in “{chart.subtitle}”")  # type: ignore[attr-defined]

    def _colors(self) -> list[str]:
        dark = is_dark(self)  # type: ignore[arg-type]
        return [series_color(slot, dark) for slot in range(len(self.run_labels))]


class CompareBarView(CompareBase, Widget):
    """Bars side by side: for each metric, one bar per run."""

    can_focus = True
    BINDINGS = [Binding("enter", "open_chart", "Open bar chart"), *_NAV_BINDINGS]
    DEFAULT_CSS = """
    CompareBarView { height: 8; border: round $primary; margin-bottom: 1; padding: 0 1; }
    CompareBarView:focus { border: round $accent; }
    """

    def __init__(
        self, chart: CompareChart, index: int, run_labels: Sequence[str], *, full_screen: bool = False
    ) -> None:
        super().__init__()
        self._init_compare(chart, index, run_labels)
        self.full_screen = full_screen
        self.groups: list[Group] | None = None
        self.note: str | None = None
        self.error = ""
        if full_screen:
            self.can_focus = False
            self.add_class("viewer-bars")

    def check_action(self, action: str, parameters: tuple) -> bool | None:
        if action == "open_chart":
            return not self.full_screen and self.groups is not None and self.note is None and not self.error
        return True

    def action_open_chart(self) -> None:
        if self.full_screen or self.groups is None or self.note is not None or self.error:
            return
        full = CompareBarView(self.chart, 0, self.run_labels, full_screen=True)
        groups = list(self.groups)
        legend = list(zip(self.run_labels, self._colors()))
        self.app.push_screen(
            ChartViewerScreen(
                full, title=self.chart.title, legend=legend, scrollable=True, populate=lambda: full.show(groups)
            )
        )

    def show(self, groups: list[Group]) -> None:
        self.groups, self.note, self.error = groups, None, ""
        self.styles.height = grouped_bars_height(groups)
        self.border_subtitle = plain_title(f"axis {self.chart.opts.range_text()}") if self.chart.opts.range_text() else ""
        self.refresh()
        if self.is_attached and self.has_focus_within:
            self.refresh_bindings()

    def show_unavailable(self, message: str) -> None:
        self.note, self.groups, self.error = message, None, ""
        if not self.full_screen:
            self.styles.height = NOTE_HEIGHT
        self.refresh()
        if self.is_attached and self.has_focus_within:
            self.refresh_bindings()

    def fail(self, message: str) -> None:
        self.error = message
        self.refresh()
        if self.is_attached and self.has_focus_within:
            self.refresh_bindings()

    def render(self) -> RenderableType:
        if self.note is not None:
            return note_renderable(self.note)
        if self.error:
            return Text(f"Error: {self.error}", style="red")
        if self.groups is None:
            return Text("loading…", style="dim")
        opts = self.chart.opts
        return render_grouped_bars(self.groups, self._colors(), max(self.content_size.width, 20), opts.ymin, opts.ymax)


class CompareBarPlotView(CompareBase, CachedPlotextPlot):
    """A bar chart drawn as a plot: the metric names along the x-axis, one line per run."""

    can_focus = True
    BINDINGS = [Binding("enter", "open_chart", "Open plot"), *_NAV_BINDINGS]
    DEFAULT_CSS = """
    CompareBarPlotView { height: 20; border: round $primary; margin-bottom: 1; }
    CompareBarPlotView:focus { border: round $accent; }
    """

    def __init__(
        self, chart: CompareChart, index: int, run_labels: Sequence[str], *, full_screen: bool = False
    ) -> None:
        super().__init__()
        self._init_compare(chart, index, run_labels)
        self.full_screen = full_screen
        self.groups: list[Group] | None = None
        self.note: str | None = None
        self.error = ""
        if full_screen:
            self.can_focus = False
            self.add_class("viewer-full")

    def render(self) -> RenderableType:
        if self.note is not None:
            return note_renderable(self.note)
        if self.error:
            return Text(f"Error: {self.error}", style="red")
        if self.groups is None:
            return Text("loading…", style="dim")
        return self._render_plot()

    def check_action(self, action: str, parameters: tuple) -> bool | None:
        if action == "open_chart":
            return not self.full_screen and self.groups is not None and self.note is None and not self.error
        return True

    def action_open_chart(self) -> None:
        if self.full_screen or self.groups is None or self.note is not None or self.error:
            return
        full = CompareBarPlotView(self.chart, 0, self.run_labels, full_screen=True)
        groups = list(self.groups)
        legend = list(zip(self.run_labels, self._colors()))
        self.app.push_screen(
            ChartViewerScreen(full, title=self.chart.title, legend=legend, populate=lambda: full.show(groups))
        )

    def _changed(self) -> None:
        self._invalidate_plot()
        self.refresh()
        if self.is_attached and self.has_focus_within:
            self.refresh_bindings()

    def show(self, groups: list[Group]) -> None:
        self.groups, self.note, self.error = groups, None, ""
        plt = self.plt
        plt.clear_figure()
        colors = self._colors()
        names = [name for name, _ in groups]
        lines = [
            (label if len(self.run_labels) > 1 else None, colors[i], [values[i] for _, values in groups])
            for i, label in enumerate(self.run_labels)
        ]
        lines.reverse()  # the first run is drawn last, on top
        draw_value_lines(plt, names, lines, self.chart.opts)
        self.border_subtitle = plain_title(f"axis {self.chart.opts.range_text()}") if self.chart.opts.range_text() else ""
        self._changed()

    def show_unavailable(self, message: str) -> None:
        self.note, self.groups, self.error = message, None, ""
        if not self.full_screen:
            self.styles.height = NOTE_HEIGHT
        self._changed()

    def fail(self, message: str) -> None:
        self.error = message
        self._changed()


class ComparePlotView(HiresMixin, CompareBase, CachedPlotextPlot):
    """One metric's curves, one per run, overlaid. If every run logged a single value it becomes bars.
    Press `h` to toggle high-resolution Pillow image rendering."""

    can_focus = True
    BINDINGS = [
        Binding("enter", "open_chart", "Open plot"),
        Binding("h", "toggle_hires", "High-res"),
        *_NAV_BINDINGS,
    ]
    DEFAULT_CSS = """
    ComparePlotView { height: 20; border: round $primary; margin-bottom: 1; }
    ComparePlotView:focus { border: round $accent; }
    ComparePlotView #hires-img { display: none; width: 1fr; height: 1fr; }
    """

    class SpecChanged(Message):
        """Posted when the user toggles high-res rendering so the layout can persist it."""

        def __init__(self, view: "ComparePlotView", spec) -> None:
            super().__init__()
            self.view = view
            self.spec = spec

    def __init__(
        self, chart: CompareChart, index: int, run_labels: Sequence[str], *, full_screen: bool = False
    ) -> None:
        super().__init__()
        self._init_compare(chart, index, run_labels)
        self._init_hires()
        self.full_screen = full_screen
        self.border_subtitle = self.border_subtitle or "loading…"
        self.bars: list[Group] | None = None  # set when every run has a single value
        self.note: str | None = None
        self._series: dict[int, list[Point]] | None = None
        self._single = False
        self._did_mount = False
        self._hires_data = None
        self._pending_hires = False
        if full_screen:
            self.can_focus = False
            self.add_class("viewer-full")

    def compose(self) -> ComposeResult:
        yield ZoomableImage(interactive=False, id="hires-img")

    def on_mount(self) -> None:
        self._did_mount = True
        if self._pending_hires and self._hires_active():
            self._pending_hires = False
            self._schedule_hires_render()

    def on_resize(self) -> None:
        self._handle_hires_resize()

    @property
    def _is_hires(self) -> bool:
        return bool(self.spec and self.spec.hires)

    def _hires_active(self) -> bool:
        return bool(self._is_hires and self._series is not None and not self._single and self.note is None)

    def _hires_payload(self):
        return self._hires_data

    def _hires_render_pil(self, payload, width_px: int, height_px: int, dark: bool, bg_rgb, *, cell_h: float = 20.0):
        from ..parallel_hires import render_line_plot_pil

        series, x_lbl, y_lbl, opts, x_is_wt, legend_items = payload
        return render_line_plot_pil(
            series, x_lbl, opts, width_px, height_px,
            y_label=y_lbl, x_is_walltime=x_is_wt, legend_items=legend_items,
            cell_h=cell_h, dark=dark, bg_rgb=bg_rgb,
        )

    def _hires_on_error(self, message: str) -> None:
        self.show_unavailable(message)

    def _set_hires_visible(self, visible: bool) -> None:
        img = self._hires_img_widget()
        if img is not None:
            img.display = visible

    def set_spec_hires(self, spec) -> None:
        self.spec = spec
        self.chart = replace(self.chart, source=spec)
        self.refresh_bindings()
        if self._series is not None:
            self.show(self._series, self._single)

    def toggle_state(self, action: str) -> bool | None:
        return self._is_hires if action == "toggle_hires" else None

    def action_toggle_hires(self) -> None:
        if self.full_screen or self.spec is None:
            return
        new_spec = replace(self.spec, hires=not self.spec.hires)
        self.set_spec_hires(new_spec)
        self.post_message(self.SpecChanged(self, new_spec))

    def check_action(self, action: str, parameters: tuple) -> bool | None:
        if action == "open_chart":
            return not self.full_screen and self._series is not None and self.note is None
        if action == "toggle_hires":
            return not self.full_screen and self.spec is not None and self._series is not None and not self._single and self.note is None
        return True

    def action_open_chart(self) -> None:
        if self.full_screen or self._series is None or self.note is not None:
            return
        legend = list(zip(self.run_labels, self._colors()))
        sub = f"in “{self.chart.subtitle}”" if self.chart.subtitle else ""
        if self._hires_active() and self._open_hires_viewer(self.chart.title, sub, legend=legend):
            return
        full = ComparePlotView(self.chart, 0, self.run_labels, full_screen=True)
        series, single = self._series, self._single
        self.app.push_screen(
            ChartViewerScreen(
                full, title=self.chart.title, subtitle=sub, legend=legend, populate=lambda: full.show(series, single)
            )
        )

    def render(self) -> RenderableType:
        if self.note is not None:
            return note_renderable(self.note)
        if self.bars is not None:
            return render_grouped_bars(self.bars, self._colors(), max(self.content_size.width, 20))
        if self._hires_active():
            return ""
        return self._render_plot()

    def show_unavailable(self, message: str) -> None:
        self._reset_hires_state()
        self._hires_data = None
        self._pending_hires = False
        self._set_hires_visible(False)
        self.note, self.bars, self._series = message, None, None
        if not self.full_screen:
            self.styles.height = NOTE_HEIGHT
        self.border_subtitle = ""
        self._invalidate_plot()
        self.refresh()
        if self.is_attached and self.has_focus_within:
            self.refresh_bindings()

    def show(self, series: Mapping[int, list[Point]], single: bool) -> None:
        """`series` maps a run's position to its points (runs without data are left out)."""
        chart, plt = self.chart, self.plt
        self._series = {k: list(v) for k, v in series.items()}
        self._single = single
        self.note = None
        plt.clear_figure()
        missing = [self.run_labels[i] for i in range(len(self.run_labels)) if not series.get(i)]
        note = f"  ·  no data: {', '.join(missing)}" if missing else ""
        if single:  # one number per run: a bar each, not a line
            self._reset_hires_state()
            self._hires_data = None
            self._pending_hires = False
            self._set_hires_visible(False)
            self.bars = [(chart.title, [latest(series.get(i, [])) for i in range(len(self.run_labels))])]
            if self.full_screen:
                self.styles.padding = (1, 2)
            else:
                self.styles.height = grouped_bars_height(self.bars)
            self.border_subtitle = plain_title(note.removeprefix("  ·  "))
            self._invalidate_plot()
            self.refresh()
            if self.is_attached and self.has_focus_within:
                self.refresh_bindings()
            return
        self.bars = None
        colors = self._colors()
        dropped, drawn, drawn_x = 0, [], []
        prepared = []
        limit = HIRES_PLOT_MAX_POINTS if self._is_hires else (FULL_PLOT_MAX_POINTS if self.full_screen else PLOT_MAX_POINTS)
        for i, points in sorted(series.items()):
            points, gone = prepare_points(points, chart.opts)  # smoothing / log axes, per run
            dropped += gone
            if points:
                drawn += [p[1] for p in points]
                drawn_x += [p[0] for p in points]
                prepared.append((i, downsample_points(points, limit)))
        x_lbl = chart.opts.xlabel or axis_label(chart.x)
        y_lbl = chart.opts.ylabel
        hires_tag = "  ·  high-res" if self._is_hires else ""
        self.border_subtitle = plain_title(f"x: {x_lbl}{plot_note(chart.opts, dropped)}{note}{hires_tag}")
        if self._is_hires:
            if not self.full_screen:
                self.styles.height = PLOT_HIRES_HEIGHT
            ordered = sorted(prepared, key=lambda item: len(item[1]) == 1)
            pil_series = [(colors[i], shown) for i, shown in ordered]
            legend_items = [(colors[i], self.run_labels[i]) for i, _ in prepared] if len(self.run_labels) > 1 else ()
            self._hires_data = (pil_series, x_lbl, y_lbl, chart.opts, chart.x == WALL_TIME, legend_items)
            self._set_hires_visible(True)
            self._last_hires_req = None
            if self._hires_is_live():
                self._pending_hires = False
                self._schedule_hires_render()
            else:
                self._pending_hires = True
            self._invalidate_plot()
            self.refresh()
            if self.is_attached and self.has_focus_within:
                self.refresh_bindings()
            return
        self._reset_hires_state()
        self._hires_data = None
        self._pending_hires = False
        self._set_hires_visible(False)
        if not self.full_screen:
            self.styles.height = PLOT_HEIGHT
        for i, shown in sorted(prepared, key=lambda item: len(item[1]) == 1):  # lone points on top
            plot_series(plt, shown, colors[i])
        plt.xlabel(x_lbl)
        self.y_axis_title = y_lbl
        apply_axis_options(plt, chart.opts, drawn, drawn_x)
        self._invalidate_plot()
        self.refresh()
        if self.is_attached and self.has_focus_within:
            self.refresh_bindings()

    def fail(self, message: str) -> None:
        self._reset_hires_state()
        self._hires_data = None
        self._pending_hires = False
        self._set_hires_visible(False)
        self.bars = None
        self._series = None
        self.plt.clear_figure()
        self.plt.title(f"Error: {message}")
        self.border_subtitle = ""
        self._invalidate_plot()
        self.refresh()
        if self.is_attached and self.has_focus_within:
            self.refresh_bindings()


# ---- tables --------------------------------------------------------------------------------------
class CompareTableView(CompareBase, DataTable):
    """The runs' versions of one wandb.Table in one table, each row marked with its run's color.
    `v` switches between keeping each run's rows together and lining up rows with the same first column."""

    can_focus = True
    BINDINGS = [
        Binding("enter", "open_chart", "Open table"),
        Binding("v", "toggle_group", "Line up rows by first column"),
    ]
    DEFAULT_CSS = """
    CompareTableView { height: 8; border: round $primary; margin-bottom: 1; }
    CompareTableView:focus { border: round $accent; }
    """

    def __init__(
        self, chart: CompareChart, index: int, run_labels: Sequence[str], *, full_screen: bool = False
    ) -> None:
        DataTable.__init__(self, cursor_type="cell", zebra_stripes=True)
        self._init_compare(chart, index, run_labels)
        self.full_screen = full_screen
        self.border_subtitle = "loading…"
        self.tables: list[TableData | None] | None = None
        self.by_key = False
        if full_screen:
            self.add_class("viewer-full")

    def check_action(self, action: str, parameters: tuple) -> bool | None:
        if action == "open_chart":
            return not self.full_screen and self.tables is not None
        return True

    def action_open_chart(self) -> None:
        if self.full_screen or self.tables is None:
            return
        full = CompareTableView(self.chart, 0, self.run_labels, full_screen=True)
        full.by_key = self.by_key
        tables = list(self.tables)
        coord = self.cursor_coordinate if self.row_count else None
        legend = list(zip(self.run_labels, self._colors()))

        def populate() -> None:
            full.show_tables(tables)
            if coord is not None and full.row_count and full.columns:
                full.move_cursor(
                    row=min(coord.row, full.row_count - 1),
                    column=min(coord.column, len(full.columns) - 1),
                    animate=False,
                )

        self.app.push_screen(
            ChartViewerScreen(full, title=self.chart.title, legend=legend, focus_widget=True, populate=populate)
        )

    def show_tables(self, tables: list[TableData | None]) -> None:
        self.tables = tables
        self._render_table()

    def _render_table(self) -> None:
        if self.tables is None:
            return
        cursor = self.cursor_coordinate if self.row_count else None  # kept across a refresh
        merged = merge_tables(self.tables, self.by_key)
        colors = self._colors()
        self.clear(columns=True)
        self.add_columns("Run", *[plain(c) for c in merged.columns])
        for run, cells in merged.rows:
            self.add_row(Text("■", style=colors[run]), *[plain(c) for c in cells])
        if not self.full_screen:
            self.styles.height = table_height(len(merged.rows))
        if cursor is not None and merged.rows:
            self.move_cursor(
                row=min(cursor.row, len(merged.rows) - 1),
                column=min(cursor.column, len(merged.columns)),
                animate=False,
            )
        notes = [f"{len(merged.rows):,} rows"]
        if merged.truncated:
            notes.append(f"first {MAX_COMPARE_ROWS} of each run")
        if merged.missing:
            notes.append("not in: " + ", ".join(self.run_labels[i] for i in merged.missing))
        notes.append("lined up by first column" if self.by_key else "grouped by run")
        subtitle = " · ".join(notes)
        self.border_subtitle = plain_title(subtitle)
        self.refresh()
        if self.full_screen and self.is_attached and hasattr(self.screen, "set_status"):
            self.screen.set_status(subtitle)
        if self.is_attached and self.has_focus_within:
            self.refresh_bindings()

    def toggle_state(self, action: str) -> bool | None:
        return self.by_key if action == "toggle_group" else None

    def action_toggle_group(self) -> None:
        self.by_key = not self.by_key
        self._render_table()
        self.refresh_bindings()  # the key shows the new state

    def show_unavailable(self, message: str) -> None:
        self.tables = None
        self.clear(columns=True)
        self.add_column("Not in the compared runs")
        self.add_row(plain(message))
        if not self.full_screen:
            self.styles.height = table_height(1)
        self.border_subtitle = ""
        if self.is_attached and self.has_focus_within:
            self.refresh_bindings()

    def fail(self, message: str) -> None:
        self.tables = None
        self.clear(columns=True)
        self.add_column("Error")
        self.add_row(plain(message))
        if not self.full_screen:
            self.styles.height = table_height(1)
        self.border_subtitle = ""
        if self.is_attached and self.has_focus_within:
            self.refresh_bindings()


# ---- images --------------------------------------------------------------------------------------
IMAGE_COMPARE_HEIGHT = 26


class CompareImageView(CompareBase, Vertical):
    """The images logged under one key by every run, side by side at the same step. One slider
    moves all runs together; a run without an image at that exact step shows its nearest one."""

    can_focus = True
    BINDINGS = [
        Binding("enter", "open_images", "Open images"),
        Binding("left", "step(-1)", "Previous step"),
        Binding("right", "step(1)", "Next step"),
        Binding("shift+left", "step(-10)", "10 steps back", show=False),
        Binding("shift+right", "step(10)", "10 steps on", show=False),
        Binding("home", "jump_to(0)", "First step", show=False),
        Binding("end", "jump_to(-1)", "Last step", show=False),
        Binding("left_square_bracket", "sub(-1)", "Previous image", key_display="["),
        Binding("right_square_bracket", "sub(1)", "Next image", key_display="]"),
        Binding("up", "screen.focus_chart(-1)", "Prev chart", show=False),
        Binding("down", "screen.focus_chart(1)", "Next chart", show=False),
    ]
    DEFAULT_CSS = """
    CompareImageView { height: 26; border: round $primary; margin-bottom: 1; }
    CompareImageView:focus { border: round $accent; }
    CompareImageView #cells { height: 1fr; }
    CompareImageView .cell { width: 1fr; height: 1fr; }
    CompareImageView .cell-sep { border-left: solid $primary; margin-left: 1; padding-left: 1; }
    CompareImageView .cell-label { height: 1; padding: 0 1; }
    CompareImageView .cell-img { height: 1fr; align: center middle; }
    CompareImageView #img-info { height: 1; color: $text-muted; padding: 0 1; }
    """

    class Wanted(Message):
        """The images for the current step should be fetched and shown."""

        def __init__(self, view: "CompareImageView") -> None:
            super().__init__()
            self.view = view

    def __init__(self, chart: CompareChart, index: int, run_labels: Sequence[str]) -> None:
        super().__init__()
        self._init_compare(chart, index, run_labels)
        self.series: list[ImageSeries | None] = []
        self.steps: list[int] = []  # every step any run has, ascending: the slider's positions
        self.cursor = StepCursor(0)
        self.sub = 0
        self.unavailable: str | None = None
        self.errors: dict[int, str] = {}
        self._step_errors: dict[int, str] = {}
        self._debounce = None
        self._shown: dict[int, Path] = {}
        self._full_paths: dict[int, Path] = {}
        self._shown_ids: dict[int, tuple[str, str]] = {}  # run -> which file its cell shows (see `wanted_id`)
        self.viewport = ImageViewport()

    def _cell_viewport_size(self) -> tuple[int, int] | None:
        sizes = [
            (p.content_size.width, p.content_size.height)
            for p in self.query(ZoomableImage)
            if p.content_size.width > 0 and p.content_size.height > 0
        ]
        if not sizes:
            return None
        return min(w for w, _ in sizes), min(h for _, h in sizes)

    def compose(self):
        with Horizontal(id="cells"):
            for i, _ in enumerate(self.run_labels):
                with Vertical(classes="cell cell-sep" if i else "cell"):
                    yield Static("", classes="cell-label")
                    with Vertical(classes="cell-img"):
                        yield ZoomableImage(
                            viewport=self.viewport,
                            interactive=False,
                            size_provider=self._cell_viewport_size,
                        )
        yield StepSlider(id="slider")
        yield Static("loading…", id="img-info")

    def check_action(self, action: str, parameters: tuple) -> bool | None:
        if action == "sub":  # only offered when some run's step has several images
            return any((s := self.step_for(r)) is not None and len(s.paths) > 1 for r in range(len(self.run_labels)))
        if action == "open_images":
            return bool(self._shown) and self.unavailable is None
        return True

    # ---- state -----------------------------------------------------------------------------------
    @property
    def target(self) -> int | None:
        return self.steps[self.cursor.index] if self.steps else None

    def step_for(self, run: int) -> ImageStep | None:
        """The run's image step shown at the current slider position."""
        series = self.series[run] if run < len(self.series) else None
        return nearest_step(series.steps, self.target) if series and self.target is not None else None

    def token(self) -> tuple[int, int]:
        return (self.target if self.target is not None else -1, self.sub)

    def wanted_id(self, run: int) -> tuple[str, str] | None:
        """The file the run's cell should show now, or None if the run has no image here."""
        step = self.step_for(run)
        if step is None:
            return None
        sub = min(self.sub, len(step.paths) - 1)
        return (step.identity(sub), step.paths[sub])

    def needs(self, run: int) -> bool:
        """Must the run's image be fetched? Not when its cell already shows that file: a run that logs less
        often keeps its nearest image over several slider positions."""
        want = self.wanted_id(run)
        return want is not None and self._shown_ids.get(run) != want

    def wants(self, token: tuple[int, int]) -> bool:
        """Is the slider still where `token` was taken? Safe to ask from a worker thread."""
        return self.is_attached and self.token() == token

    def frame_request(self, run: int):
        images = list(self.query(ZoomableImage))
        return images[run].frame_request() if 0 <= run < len(images) else None

    def _leave_unavailable(self) -> None:
        if self.unavailable is not None:  # the key appeared (e.g. on refresh): back to full size
            self.unavailable = None
            self.query_one("#cells").display = True
            self.query_one("#slider").display = True
            self.styles.min_height = None
            self.styles.height = IMAGE_COMPARE_HEIGHT
            self.query_one("#img-info", Static).styles.height = 1

    def set_series(
        self,
        series: list[ImageSeries | None],
        keep_position: bool = False,
        step_errors: Mapping[int, str] | None = None,
    ) -> None:
        """The runs' image steps. First time the newest step is shown; on a refresh the slider stays."""
        if not self.is_attached:
            return
        self._leave_unavailable()
        previous = self.target
        was_end = self.cursor.at_end
        self.series, self.steps = series, union_steps(series)
        self._step_errors = dict(step_errors or {})
        n = len(self.steps)
        if not keep_position or was_end or previous is None:
            self.cursor = StepCursor(n, n - 1)
        else:
            nearest = min(range(n), key=lambda i: abs(self.steps[i] - previous)) if n else 0
            self.cursor = StepCursor(n, nearest)
        self._sync(immediate=True)

    def show_unavailable(self, message: str) -> None:
        if not self.is_attached:
            return
        self.unavailable = message
        self.query_one("#cells").display = False
        self.query_one("#slider").display = False
        self.styles.min_height = NOTE_HEIGHT
        self.styles.height = "auto"
        info = self.query_one("#img-info", Static)
        info.styles.height = "auto"
        info.update(plain(message))

    # ---- showing -----------------------------------------------------------------------------------
    def _labels(self) -> None:
        colors = self._colors()
        for run, cell in enumerate(self.query(".cell-label")):
            step = self.step_for(run)
            text = Text(no_wrap=True, overflow="ellipsis")
            text.append("■ ", style=colors[run])
            if step is None:
                if run in self._step_errors:
                    text.append(self._step_errors[run], style="red")
                else:
                    text.append("not logged", style="dim")
            else:
                text.append(f"step {step.step}", style="dim" if step.step == self.target else "yellow")
                if run in self._step_errors:
                    text.append(f"  {self._step_errors[run]}", style="red")
            if run in self.errors:
                text.append(f"  {self.errors[run]}", style="red")
            cell.update(text)

    def _update_img_info(self) -> None:
        info = f"step {self.target} · {self.cursor.index + 1}/{len(self.steps)}" if self.steps else "No images were logged."
        self.query_one("#img-info", Static).update(plain(info))

    def _sync(self, immediate: bool = False) -> None:
        self.query_one("#slider", StepSlider).set_position(self.cursor.index, len(self.steps))
        self.errors = {}
        for run, image in enumerate(self.query(ZoomableImage)):
            want = self.wanted_id(run)
            if want is not None and self._shown_ids.get(run) == want:
                continue  # already showing exactly this file
            self._shown.pop(run, None)
            self._full_paths.pop(run, None)
            self._shown_ids.pop(run, None)
            if want is None and image.path is not None:
                image.set_image(None)  # nothing logged here: no stale picture of another step
        self._labels()
        self.refresh_bindings()
        self._update_img_info()
        if any(self.needs(run) for run in range(len(self.run_labels))):
            if self._debounce is not None:
                self._debounce.stop()
                self._debounce = None
            if immediate:
                self._post_wanted()
            else:
                self._debounce = self.set_timer(DEBOUNCE, self._post_wanted)

    def _post_wanted(self, wait_for_size: bool = True) -> None:
        """Ask for the images; without a size yet (just added), after one refresh (see ImageChartView)."""
        if not self.is_attached:
            return
        unsized = any(self.needs(r) and self.frame_request(r) is None for r in range(len(self.run_labels)))
        if wait_for_size and unsized:
            self.call_after_refresh(self._post_wanted, False)
        else:
            self.post_message(self.Wanted(self))

    def show_image(
        self, run: int, path: Path, token: tuple[int, int], original: Path | None = None, frame=None
    ) -> None:
        if not self.is_attached or token != self.token():  # the slider has moved on or the view was removed
            return
        images = list(self.query(ZoomableImage))
        if not (0 <= run < len(images)):
            return
        full_path = original or path
        try:
            images[run].set_image(path, full_path, frame)
        except IMAGE_ERRORS as exc:
            self._shown.pop(run, None)
            self._full_paths.pop(run, None)
            self._shown_ids.pop(run, None)
            self.fail(run, f"Could not read image: {exc}", token)
            return
        self._shown[run] = path
        self._full_paths[run] = full_path
        self._shown_ids[run] = self.wanted_id(run)
        if self.has_focus_within:
            self.refresh_bindings()

    def action_open_images(self) -> None:
        if not self._shown or self.unavailable is not None:
            return
        colors = self._colors()
        legend = list(zip(self.run_labels, colors))
        items = []
        for run in range(len(self.run_labels)):
            step = self.step_for(run)
            tag = f"step {step.step}" if step is not None else "not logged"
            items.append((tag, self._full_paths.get(run) or self._shown.get(run), colors[run]))
        sub = f"step {self.target} · {self.cursor.index + 1}/{len(self.steps)}" if self.steps else ""
        self.app.push_screen(
            ImageViewerScreen(items, title=self.chart.title, subtitle=sub, viewport=self.viewport, legend=legend)
        )

    def fail(self, run: int, message: str, token: tuple[int, int]) -> None:
        if not self.is_attached or token != self.token():
            return
        self.errors[run] = message
        self._labels()

    # ---- keys ----------------------------------------------------------------------------------------
    def action_step(self, delta: int) -> None:
        if self.cursor.move(delta):
            self.sub = 0
            self._sync()

    def action_jump_to(self, index: int) -> None:
        if self.cursor.jump(self.cursor.n - 1 if index < 0 else index):
            self.sub = 0
            self._sync()

    def action_sub(self, delta: int) -> None:
        most = max((len(s.paths) for r in range(len(self.run_labels)) if (s := self.step_for(r))), default=1)
        if 0 <= self.sub + delta < most:
            self.sub += delta
            self._sync()

    def on_step_slider_jumped(self, event: StepSlider.Jumped) -> None:
        event.stop()
        if self.cursor.jump(event.index):
            self.sub = 0
            self._sync()


# ---- audio ---------------------------------------------------------------------------------------
AUDIO_COMPARE_HEIGHT = 16


class CompareAudioView(CompareBase, Vertical):
    """The audio logged under one key by every run: the waveforms side by side at the same step, one
    slider for all. Only one clip plays at a time, the one of the run being listened to (`l` changes it)."""

    can_focus = True
    BINDINGS = [
        Binding("space", "toggle_play", "Play"),
        Binding("l", "listen_next", "Next audio"),
        Binding("left", "step(-1)", "Previous step"),
        Binding("right", "step(1)", "Next step"),
        Binding("shift+left", "step(-10)", "10 steps back", show=False),
        Binding("shift+right", "step(10)", "10 steps on", show=False),
        Binding("home", "jump_to(0)", "First step", show=False),
        Binding("end", "jump_to(-1)", "Last step", show=False),
        Binding("left_square_bracket", "sub(-1)", "Previous clip", key_display="["),
        Binding("right_square_bracket", "sub(1)", "Next clip", key_display="]"),
        Binding("up", "screen.focus_chart(-1)", "Prev chart", show=False),
        Binding("down", "screen.focus_chart(1)", "Next chart", show=False),
    ]
    DEFAULT_CSS = """
    CompareAudioView { height: 16; border: round $primary; margin-bottom: 1; }
    CompareAudioView:focus { border: round $accent; }
    CompareAudioView #cells { height: 1fr; }
    CompareAudioView .cell { width: 1fr; height: 1fr; }
    CompareAudioView .cell-sep { border-left: solid $primary; margin-left: 1; padding-left: 1; }
    CompareAudioView .cell-label { height: 1; padding: 0 1; }
    CompareAudioView AudioPlayerView { padding: 0 1; }
    CompareAudioView #audio-info { height: 1; color: $text-muted; padding: 0 1; }
    """

    class Wanted(Message):
        """The clips for the current step should be fetched and shown."""

        def __init__(self, view: "CompareAudioView") -> None:
            super().__init__()
            self.view = view

    def __init__(self, chart: CompareChart, index: int, run_labels: Sequence[str]) -> None:
        super().__init__()
        self._init_compare(chart, index, run_labels)
        self.series: list[ImageSeries | None] = []
        self.steps: list[int] = []  # every step any run has, ascending: the slider's positions
        self.cursor = StepCursor(0)
        self.sub = 0
        self.listen = 0  # the run whose clip Space plays
        self.unavailable: str | None = None
        self.errors: dict[int, str] = {}
        self._step_errors: dict[int, str] = {}
        self._debounce = None
        self._shown_ids: dict[int, tuple[str, str]] = {}  # run -> which clip its waveform shows (see `wanted_id`)

    def compose(self):
        with Horizontal(id="cells"):
            for i, _ in enumerate(self.run_labels):
                with Vertical(classes="cell cell-sep" if i else "cell"):
                    yield Static("", classes="cell-label")
                    yield AudioPlayerView()
        yield StepSlider(id="slider")
        yield Static("loading…", id="audio-info")

    # ---- keys ----------------------------------------------------------------------------------------
    def players(self) -> list[AudioPlayerView]:
        return list(self.query(AudioPlayerView))

    def runs_with_clips(self) -> list[int]:
        return [r for r in range(len(self.run_labels)) if self.step_for(r) is not None]

    def check_action(self, action: str, parameters: tuple) -> bool | None:
        if action == "sub":
            return any((s := self.step_for(r)) is not None and len(s.paths) > 1 for r in range(len(self.run_labels)))
        if action == "toggle_play":
            return self.unavailable is None and self._listened().path is not None if self.players() else False
        if action == "listen_next":
            return len(self.runs_with_clips()) > 1 and self.unavailable is None
        return True

    def key_label(self, action: str) -> str | None:
        if action == "toggle_play":
            return play_label(self._listened().state) if self.players() else "Play"
        return None

    def _listened(self) -> AudioPlayerView:
        players = self.players()
        return players[min(self.listen, len(players) - 1)]

    def on_audio_player_view_state_changed(self, event: AudioPlayerView.StateChanged) -> None:
        event.stop()
        if not self.is_attached:
            return
        self.refresh_bindings()
        self._labels()

    def action_toggle_play(self) -> None:
        players = self.players()
        if not players:
            return
        message = toggle_playback(self.app, self._listened())
        if message:
            self.notify(message, severity="warning")
        for view in players:
            view.refresh()
        self.refresh_bindings()

    def action_listen_next(self) -> None:
        """Listen to the next run that has a clip here. If something is playing, that clip takes over
        at once (one clip plays at a time)."""
        if not self.players():
            return
        candidates = self.runs_with_clips()
        if len(candidates) < 2:
            return
        after = [r for r in candidates if r > self.listen]
        new = after[0] if after else candidates[0]
        was_playing = self._listened().state != "stopped"
        if was_playing:
            self.app.audio_player.stop()
        self.listen = new
        if was_playing and self._listened().path is not None:
            message = toggle_playback(self.app, self._listened())
            if message:
                self.notify(message, severity="warning")
        self._labels()
        self.refresh_bindings()

    def on_unmount(self) -> None:
        player = self.app.audio_player
        if any(v.path is not None and player.is_playing(v.path) for v in self.players()):
            player.stop()

    # ---- state -----------------------------------------------------------------------------------
    @property
    def target(self) -> int | None:
        return self.steps[self.cursor.index] if self.steps else None

    def step_for(self, run: int) -> ImageStep | None:
        series = self.series[run] if run < len(self.series) else None
        return nearest_step(series.steps, self.target) if series and self.target is not None else None

    def token(self) -> tuple[int, int]:
        return (self.target if self.target is not None else -1, self.sub)

    def wanted_id(self, run: int) -> tuple[str, str] | None:
        """The clip the run's waveform should show now, or None if the run has no clip here."""
        step = self.step_for(run)
        if step is None:
            return None
        sub = min(self.sub, len(step.paths) - 1)
        return (step.identity(sub), step.paths[sub])

    def needs(self, run: int) -> bool:
        """Must the run's clip be fetched? Not when its waveform already shows that clip."""
        want = self.wanted_id(run)
        return want is not None and self._shown_ids.get(run) != want

    def wants(self, token: tuple[int, int]) -> bool:
        """Is the slider still where `token` was taken? Safe to ask from a worker thread."""
        return self.is_attached and self.token() == token

    def _leave_unavailable(self) -> None:
        if self.unavailable is not None:
            self.unavailable = None
            self.query_one("#cells").display = True
            self.query_one("#slider").display = True
            self.styles.min_height = None
            self.styles.height = AUDIO_COMPARE_HEIGHT
            self.query_one("#audio-info", Static).styles.height = 1

    def set_series(
        self,
        series: list[ImageSeries | None],
        keep_position: bool = False,
        step_errors: Mapping[int, str] | None = None,
    ) -> None:
        if not self.is_attached:
            return
        self._leave_unavailable()
        previous = self.target
        was_end = self.cursor.at_end
        self.series, self.steps = series, union_steps(series)
        self._step_errors = dict(step_errors or {})
        n = len(self.steps)
        if not keep_position or was_end or previous is None:
            self.cursor = StepCursor(n, n - 1)
        else:
            nearest = min(range(n), key=lambda i: abs(self.steps[i] - previous)) if n else 0
            self.cursor = StepCursor(n, nearest)
        have = self.runs_with_clips()
        if have and self.listen not in have:
            self.listen = have[0]
        self._sync(immediate=True)

    def show_unavailable(self, message: str) -> None:
        if not self.is_attached:
            return
        self.unavailable = message
        self.query_one("#cells").display = False
        self.query_one("#slider").display = False
        self.styles.min_height = NOTE_HEIGHT
        self.styles.height = "auto"
        info = self.query_one("#audio-info", Static)
        info.styles.height = "auto"
        info.update(plain(message))

    # ---- showing -----------------------------------------------------------------------------------
    def _labels(self) -> None:
        colors = self._colors()
        for run, cell in enumerate(self.query(".cell-label")):
            step = self.step_for(run)
            marker = "♪ " if run == self.listen and step is not None else "■ "
            text = Text(no_wrap=True, overflow="ellipsis")
            text.append(marker, style=colors[run])
            text.append(self.run_labels[run])
            if step is None:
                if run in self._step_errors:
                    text.append(f"  {self._step_errors[run]}", style="red")
                else:
                    text.append("  not logged", style="dim")
            else:
                text.append(f"  step {step.step}", style="dim" if step.step == self.target else "yellow")
                if step.caption(min(self.sub, len(step.paths) - 1)):
                    text.append(f"  {step.caption(min(self.sub, len(step.paths) - 1))}", style="dim")
            if run in self.errors:
                text.append(f"  {self.errors[run]}", style="red")
            cell.update(text)

    def _sync(self, immediate: bool = False) -> None:
        self.query_one("#slider", StepSlider).set_position(self.cursor.index, len(self.steps))
        self.errors = {}
        for run, view in enumerate(self.players()):
            want = self.wanted_id(run)
            if want is not None and self._shown_ids.get(run) == want:
                continue  # the same clip as before: its waveform (and its playback) stay
            # another clip: whatever played from this cell stops, the old waveform goes
            self._shown_ids.pop(run, None)
            if view.path is not None and self.app.audio_player.is_playing(view.path):
                self.app.audio_player.stop()
            view.clear("" if want else "not logged")
        info = f"step {self.target} · {self.cursor.index + 1}/{len(self.steps)}" if self.steps else "No audio was logged."
        self.query_one("#audio-info", Static).update(plain(info))
        self._labels()
        self.refresh_bindings()
        if any(self.needs(run) for run in range(len(self.run_labels))):
            if self._debounce is not None:
                self._debounce.stop()
                self._debounce = None
            if immediate:
                self.post_message(self.Wanted(self))
            else:
                self._debounce = self.set_timer(DEBOUNCE, lambda: self.post_message(self.Wanted(self)))

    def show_clip(self, run: int, path: Path, waveform, token: tuple[int, int], note: str = "") -> None:
        if not self.is_attached or token != self.token():  # the slider has moved on or the view was removed
            return
        players = self.players()
        if not (0 <= run < len(players)):
            return
        players[run].set_clip(path, waveform, note)
        self._shown_ids[run] = self.wanted_id(run)
        if self.has_focus_within:
            self.refresh_bindings()

    def fail(self, run: int, message: str, token: tuple[int, int]) -> None:
        if not self.is_attached or token != self.token():
            return
        self.errors[run] = message
        self._labels()

    # ---- keys ----------------------------------------------------------------------------------------
    def action_step(self, delta: int) -> None:
        if self.cursor.move(delta):
            self.sub = 0
            self._sync()

    def action_jump_to(self, index: int) -> None:
        if self.cursor.jump(self.cursor.n - 1 if index < 0 else index):
            self.sub = 0
            self._sync()

    def action_sub(self, delta: int) -> None:
        most = max((len(s.paths) for r in range(len(self.run_labels)) if (s := self.step_for(r))), default=1)
        if 0 <= self.sub + delta < most:
            self.sub += delta
            self._sync()

    def on_step_slider_jumped(self, event: StepSlider.Jumped) -> None:
        event.stop()
        if self.cursor.jump(event.index):
            self.sub = 0
            self._sync()


# ---- cross-run plots (Parallel Coordinates, Scatter, PCA) ---------------------------------------
from .cross_widgets import PCAPlotView, ParallelCoordsView, ScatterPlotView


class CompareParallelView(CompareBase, ParallelCoordsView):
    def __init__(self, chart: CompareChart, index: int, run_labels: Sequence[str]) -> None:
        assert chart.source is not None
        ParallelCoordsView.__init__(self, chart.source, index)
        self._init_compare(chart, index, run_labels)


class CompareScatterView(CompareBase, ScatterPlotView):
    def __init__(self, chart: CompareChart, index: int, run_labels: Sequence[str]) -> None:
        assert chart.source is not None
        ScatterPlotView.__init__(self, chart.source, index)
        self._init_compare(chart, index, run_labels)


class ComparePCAView(CompareBase, PCAPlotView):
    def __init__(self, chart: CompareChart, index: int, run_labels: Sequence[str]) -> None:
        assert chart.source is not None
        PCAPlotView.__init__(self, chart.source, index)
        self._init_compare(chart, index, run_labels)
