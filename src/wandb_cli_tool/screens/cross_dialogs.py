"""Add/edit dialogs for cross-run plots: Parallel Coordinates, Scatter, and PCA."""

from __future__ import annotations

from typing import Sequence

from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.widgets import Button, Checkbox, Input, Label, OptionList, Select, Static
from textual.widgets.option_list import Option

from ..charts import DEFAULT_FONT_SIZE, PARALLEL, PCA, SCATTER, ChartOptions, ChartSpec, MAX_CROSS_AXES, parse_font_size, parse_options
from ..crossplots import INDEX_FIELD, RUNTIME_FIELD, WALLTIME_FIELD, field_name, parse_field
from ..plain import plain, plain_title
from .chart_dialogs import MetricPicker, XAxisPicker, _move_order_item
from .dialogs import CancellableDialog

FieldValue = tuple[bool, str]  # (is_metric_or_run, full_field_key)


def _picker_label(field: str) -> str:
    if field == INDEX_FIELD:
        return "index (submission order)  [run]"
    if field == WALLTIME_FIELD:
        return "walltime (wall time)  [run]"
    if field == RUNTIME_FIELD:
        return "runtime (s)  [run]"
    kind, name = parse_field(field)
    return f"{name}  [{kind}]"


def _field_picker_options(params: Sequence[str], metrics: Sequence[str]) -> list[tuple[str, FieldValue]]:
    opts: list[tuple[str, FieldValue]] = []
    for p in params:
        opts.append((_picker_label(p), (False, p)))
    for m in metrics:
        opts.append((_picker_label(m), (True, m)))
    return opts


def _single_field_choices(
    params: Sequence[str],
    metrics: Sequence[str],
    current: str = "",
    *,
    built_ins_first: bool = False,
) -> list[tuple[str, str]]:
    choices: list[tuple[str, str]] = []
    seen: set[str] = set()

    def add(field: str) -> None:
        if field and field not in seen:
            choices.append((_picker_label(field), field))
            seen.add(field)

    if built_ins_first:
        for b in (INDEX_FIELD, WALLTIME_FIELD, RUNTIME_FIELD):
            if b in metrics or b in params or b == INDEX_FIELD:
                add(b)
    for p in params:
        add(p)
    for m in metrics:
        add(m)
    if current:
        add(current)
    return choices


def _metric_only_choices(metrics: Sequence[str], params: Sequence[str], current: str = "") -> list[tuple[str, str]]:
    choices = [(_picker_label(m), m) for m in metrics]
    seen = set(metrics)
    if current and current not in seen:
        choices.append((_picker_label(current), current))
    if not choices:
        choices = [(_picker_label(p), p) for p in params]
    return choices


def _to_field_value(field: str) -> FieldValue:
    kind, _ = parse_field(field)
    return (kind != "param", field)


class _FieldPicker(XAxisPicker):
    """Single-choice filterable dropdown field picker with unique widget IDs so multiple can live in one dialog."""

    def __init__(self, choices: Sequence[tuple[str, str]], value: str | None = None, *, prefix: str = "f", **kwargs) -> None:
        self.FILTER_ID = f"{prefix}-filter"
        self.CHOICES_ID = f"{prefix}-choices"
        self.ARROW_ID = f"{prefix}-arrow"
        self.PLACEHOLDER = "Type to filter…"
        super().__init__(choices, value=value, **kwargs)


class ParallelCoordsDialog(CancellableDialog):
    """Add or edit a Parallel Coordinates plot: parameter/metric axes in order + right-most score axis."""

    BINDINGS = [
        ("ctrl+up", "move(-1)", "Move up"),
        ("ctrl+down", "move(1)", "Move down"),
        ("ctrl+l", "toggle_log", "Toggle log scale"),
    ]
    DEFAULT_CSS = """
    ParallelCoordsDialog > Vertical { width: 106; max-width: 96%; height: auto; max-height: 96%; border: round $accent; padding: 1 2 1 2; background: $surface; }
    ParallelCoordsDialog #fields { height: auto; max-height: 76vh; }
    ParallelCoordsDialog #fields Horizontal { height: auto; margin-top: 0; }
    ParallelCoordsDialog #buttons { height: auto; margin-top: 1; }
    ParallelCoordsDialog #order { height: auto; max-height: 8; margin-bottom: 0; }
    ParallelCoordsDialog .opt-wide { width: 3fr; height: auto; margin-right: 1; }
    ParallelCoordsDialog .opt-narrow { width: 1fr; height: auto; }
    ParallelCoordsDialog #check-row Checkbox { width: auto; margin-right: 2; }
    ParallelCoordsDialog Input { margin-bottom: 0; }
    ParallelCoordsDialog #pc-error { color: $error; }
    """

    def __init__(
        self,
        params: Sequence[str],
        metrics: Sequence[str],
        initial: ChartSpec | None = None,
        default_higher: set[str] | None = None,
        default_logs: set[str] | None = None,
    ) -> None:
        super().__init__()
        self.params = list(params)
        self.metrics = list(metrics)
        self.initial = initial
        self.default_higher = set(default_higher or ())
        self.log_axes: set[str] = set(initial.log_axes if initial else (default_logs or ()))
        self._initial_axes: list[FieldValue] = [_to_field_value(f) for f in initial.more] if initial else []
        self._options = _field_picker_options(self.params, self.metrics)
        seen = {val for _, val in self._options}
        for val in self._initial_axes:
            if val not in seen:
                kind = "metric" if val[0] else "param"
                self._options.append((f"{field_name(val[1])}  [{kind}]", val))
                seen.add(val)
        self._labels = {val: label for label, val in self._options}
        self._cursor: int | None = None
        score_default = initial.y if initial else (self.metrics[0] if self.metrics else (self.params[-1] if self.params else None))
        self._score_default = score_default
        self._higher_default = initial.higher_is_better if initial else (score_default in self.default_higher if score_default else False)

    def compose(self) -> ComposeResult:
        font_text = "" if (self.initial is None or self.initial.opts.font_size is None) else f"{self.initial.opts.font_size:.10g}"
        heading = "Edit parallel coordinates" if self.initial else "Add parallel coordinates"
        box = Vertical()
        box.border_title = plain_title(heading)
        with box:
            with VerticalScroll(id="fields"):
                yield Label("Axes (parameters or metrics, left to right):")
                yield MetricPicker(self._options, limit=MAX_CROSS_AXES - 1, initial=self._initial_axes, id="picker")
                yield Label("Axis order (Ctrl+↑ / Ctrl+↓ moves; Ctrl+L toggles log):", id="order-label")
                yield OptionList(id="order")
                with Horizontal(id="score-row"):
                    with Vertical(classes="opt-wide"):
                        yield Label("Score axis (right-most, colored bad to good):")
                        yield _FieldPicker(
                            _single_field_choices(self.metrics, self.params, self._score_default or ""),
                            value=self._score_default,
                            prefix="score",
                            id="score-picker",
                        )
                    with Vertical(classes="opt-narrow"):
                        yield Label("Font size:")
                        yield Input(font_text, placeholder=f"{DEFAULT_FONT_SIZE:g}", id="font-size")
                with Horizontal(id="check-row"):
                    yield Checkbox("Higher score is better", self._higher_default, id="higher")
                    yield Checkbox("High-resolution image rendering", bool(self.initial and self.initial.hires), id="hires")
            yield Static("", id="pc-error")
            with Horizontal(id="buttons"):
                yield Button("Apply" if self.initial else "Add plot", variant="primary", id="ok")
                yield Button("Cancel", id="cancel")

    def on_mount(self) -> None:
        self._refresh_order()
        self.query_one("#filter", Input).focus()

    def _error(self, text: str) -> None:
        self.query_one("#pc-error", Static).update(plain(text))

    def _refresh_order(self, highlight: int | None = None) -> None:
        order = self.query_one("#order", OptionList)
        chosen = self.query_one("#picker", MetricPicker).chosen
        order.clear_options()
        order.add_options(
            [
                Option(plain(f"{i + 1}. {self._labels[v]}{'  [log]' if v[1] in self.log_axes else ''}"))
                for i, v in enumerate(chosen)
            ]
        )
        has_items = bool(chosen)
        order.display = has_items
        for lbl in self.query("#order-label"):
            lbl.display = has_items
        if has_items:
            order.highlighted = min(highlight, len(chosen) - 1) if highlight is not None else len(chosen) - 1

    def on_metric_picker_changed(self, event: MetricPicker.Changed) -> None:
        self._error("")
        cursor, self._cursor = self._cursor, None
        self._refresh_order(cursor)

    def on_metric_picker_limit_reached(self, event: MetricPicker.LimitReached) -> None:
        self._error(f"A parallel coordinates plot can show at most {MAX_CROSS_AXES} axes.")

    def action_move(self, delta: int) -> None:
        self._cursor = _move_order_item(self.query_one("#picker", MetricPicker), self.query_one("#order", OptionList), delta)

    def action_toggle_log(self) -> None:
        order = self.query_one("#order", OptionList)
        chosen = self.query_one("#picker", MetricPicker).chosen
        if order.highlighted is None or not (0 <= order.highlighted < len(chosen)):
            return
        idx = order.highlighted
        field = chosen[idx][1]
        if field in self.log_axes:
            self.log_axes.discard(field)
        else:
            self.log_axes.add(field)
        self._refresh_order(idx)

    def _submit(self) -> None:
        chosen = self.query_one("#picker", MetricPicker).chosen
        if not chosen:
            self._error("Tick at least one parameter or metric axis.")
            return
        score = self.query_one("#score-picker", _FieldPicker).value
        if score is None:
            self._error("Choose a score axis.")
            return
        fs = parse_font_size(self.query_one("#font-size", Input).value)
        if isinstance(fs, str):
            self._error(fs)
            return
        axes = tuple(field for _, field in chosen)
        logs = tuple(f for f in (*axes, score) if f in self.log_axes)
        higher = self.query_one("#higher", Checkbox).value
        self.dismiss(
            ChartSpec(
                y=score,
                kind=PARALLEL,
                more=axes,
                opts=ChartOptions(font_size=fs),
                higher_is_better=higher,
                log_axes=logs,
                hires=self.query_one("#hires", Checkbox).value,
            )
        )


class ScatterDialog(CancellableDialog):
    """Add or edit a Scatter plot with optional regression line, Pareto envelope, and coloring."""

    DEFAULT_CSS = """
    ScatterDialog > Vertical { width: 108; max-width: 96%; height: auto; max-height: 96%; border: round $accent; padding: 1 2 1 2; background: $surface; }
    ScatterDialog #fields { height: auto; max-height: 76vh; }
    ScatterDialog #fields Horizontal { height: auto; margin-top: 0; }
    ScatterDialog #buttons { height: auto; margin-top: 1; }
    ScatterDialog .opt-col { width: 1fr; height: auto; margin-right: 1; }
    ScatterDialog .opt-wide { width: 2fr; height: auto; margin-right: 1; }
    ScatterDialog #check-row Checkbox { width: auto; margin-right: 2; }
    ScatterDialog Input { margin-bottom: 0; }
    ScatterDialog #scatter-error { color: $error; }
    """

    def __init__(
        self,
        params: Sequence[str],
        metrics: Sequence[str],
        initial: ChartSpec | None = None,
        default_higher: set[str] | None = None,
    ) -> None:
        super().__init__()
        self.params = list(params)
        self.metrics = list(metrics)
        self.initial = initial
        self.default_higher = set(default_higher or ())
        self._x_default = initial.x if initial else (self.params[0] if self.params else (self.metrics[0] if self.metrics else ""))
        self._y_default = initial.y if initial else (self.metrics[0] if self.metrics else (self.params[-1] if self.params else ""))
        self._color_mode = initial.color_mode if initial else "single"
        self._color_by = (initial.color_by if initial else "") or self._y_default
        self._higher = initial.higher_is_better if initial else (self._color_by in self.default_higher)

    def compose(self) -> ComposeResult:
        o = self.initial.opts if self.initial else ChartOptions()

        def text(v: float | None) -> str:
            return "" if v is None else f"{v:.10g}"

        heading = "Edit scatter plot" if self.initial else "Add scatter plot"
        box = Vertical()
        box.border_title = plain_title(heading)
        with box:
            with VerticalScroll(id="fields"):
                with Horizontal(id="xy-row"):
                    with Vertical(classes="opt-col"):
                        yield Label("X-axis:")
                        yield _FieldPicker(
                            _single_field_choices(self.params, self.metrics, self._x_default, built_ins_first=True),
                            value=self._x_default or None,
                            prefix="sx",
                            id="x-picker",
                        )
                    with Vertical(classes="opt-col"):
                        yield Label("Y-axis:")
                        yield _FieldPicker(
                            _single_field_choices(self.metrics, self.params, self._y_default),
                            value=self._y_default or None,
                            prefix="sy",
                            id="y-picker",
                        )
                with Horizontal(id="label-row"):
                    with Vertical(classes="opt-col"):
                        yield Label("X-axis label:")
                        yield Input(o.xlabel, placeholder="auto", id="xlabel")
                    with Vertical(classes="opt-col"):
                        yield Label("Y-axis label:")
                        yield Input(o.ylabel, placeholder="auto", id="ylabel")
                with Horizontal(id="style-row"):
                    with Vertical(classes="opt-col"):
                        yield Label("Pareto line:")
                        yield Select(
                            [
                                ("Off", "off"),
                                ("Maximum so far", "max"),
                                ("Minimum so far", "min"),
                            ],
                            value=self.initial.pareto if self.initial else "off",
                            allow_blank=False,
                            id="pareto",
                        )
                    with Vertical(classes="opt-col"):
                        yield Label("Dot coloring:")
                        yield Select(
                            [
                                ("Single color", "single"),
                                ("Distinct color per run", "run"),
                                ("Color by metric / parameter", "metric"),
                            ],
                            value=self._color_mode,
                            allow_blank=False,
                            id="color-mode",
                        )
                with Horizontal(id="color-row"):
                    with Vertical(classes="opt-wide"):
                        yield Label("Color metric / parameter:", id="color-by-label")
                        yield _FieldPicker(
                            _single_field_choices(self.metrics, self.params, self._color_by),
                            value=self._color_by or None,
                            prefix="sc",
                            id="color-picker",
                        )
                    with Vertical(classes="opt-col"):
                        yield Label(" ", id="higher-spacer")
                        yield Checkbox("Higher is better", self._higher, id="higher")
                with Horizontal(id="opts-row"):
                    with Vertical(classes="opt-col"):
                        yield Label("X min")
                        yield Input(text(o.xmin), placeholder="auto", id="xmin")
                    with Vertical(classes="opt-col"):
                        yield Label("X max")
                        yield Input(text(o.xmax), placeholder="auto", id="xmax")
                    with Vertical(classes="opt-col"):
                        yield Label("Y min")
                        yield Input(text(o.ymin), placeholder="auto", id="ymin")
                    with Vertical(classes="opt-col"):
                        yield Label("Y max")
                        yield Input(text(o.ymax), placeholder="auto", id="ymax")
                    with Vertical(classes="opt-col"):
                        yield Label("Font size")
                        yield Input(text(o.font_size), placeholder=f"{DEFAULT_FONT_SIZE:g}", id="font-size")
                with Horizontal(id="check-row"):
                    yield Checkbox("OLS line (R²)", bool(self.initial and self.initial.regression), id="regression")
                    yield Checkbox("Log x-axis", o.logx, id="logx")
                    yield Checkbox("Log y-axis", o.logy, id="logy")
                    yield Checkbox("Grid", o.grid, id="grid")
                    yield Checkbox("High-res", bool(self.initial and self.initial.hires), id="hires")
            yield Static("", id="scatter-error")
            with Horizontal(id="buttons"):
                yield Button("Apply" if self.initial else "Add scatter plot", variant="primary", id="ok")
                yield Button("Cancel", id="cancel")

    def on_mount(self) -> None:
        self._sync_color_fields()
        self.query_one("#sx-filter", Input).focus()

    def _sync_color_fields(self) -> None:
        mode = str(self.query_one("#color-mode", Select).value)
        show = mode == "metric"
        self.query_one("#color-row").display = show
        self.query_one("#color-by-label").display = show
        self.query_one("#color-picker").display = show
        self.query_one("#higher-spacer").display = show
        self.query_one("#higher").display = show

    def on_select_changed(self, event: Select.Changed) -> None:
        if event.select.id == "color-mode":
            self._sync_color_fields()

    def _error(self, text: str) -> None:
        self.query_one("#scatter-error", Static).update(plain(text))

    def _submit(self) -> None:
        x = self.query_one("#x-picker", _FieldPicker).value
        y = self.query_one("#y-picker", _FieldPicker).value
        if x is None or y is None:
            self._error("Choose both an x-axis and a y-axis.")
            return
        opts = parse_options(
            self.query_one("#ymin", Input).value,
            self.query_one("#ymax", Input).value,
            "",
            self.query_one("#logy", Checkbox).value,
            self.query_one("#logx", Checkbox).value,
            self.query_one("#xmin", Input).value,
            self.query_one("#xmax", Input).value,
            self.query_one("#grid", Checkbox).value,
            xlabel=self.query_one("#xlabel", Input).value,
            ylabel=self.query_one("#ylabel", Input).value,
            font_size=self.query_one("#font-size", Input).value,
        )
        if isinstance(opts, str):
            self._error(opts)
            return
        mode = str(self.query_one("#color-mode", Select).value)
        color_by = ""
        if mode == "metric":
            color_by = self.query_one("#color-picker", _FieldPicker).value or ""
            if not color_by:
                self._error("Choose a metric or parameter for coloring.")
                return
        self.dismiss(
            ChartSpec(
                y=y,
                x=x,
                kind=SCATTER,
                opts=opts,
                higher_is_better=self.query_one("#higher", Checkbox).value,
                color_mode=mode,
                color_by=color_by,
                regression=self.query_one("#regression", Checkbox).value,
                pareto=str(self.query_one("#pareto", Select).value),
                hires=self.query_one("#hires", Checkbox).value,
            )
        )


class PCADialog(CancellableDialog):
    """Add or edit a 2D PCA plot over checked parameters, colored by an objective metric."""

    DEFAULT_CSS = """
    PCADialog > Vertical { width: 106; max-width: 96%; height: auto; max-height: 96%; border: round $accent; padding: 1 2 1 2; background: $surface; }
    PCADialog #fields { height: auto; max-height: 76vh; }
    PCADialog #fields Horizontal { height: auto; margin-top: 0; }
    PCADialog #buttons { height: auto; margin-top: 1; }
    PCADialog .opt-col { width: 1fr; height: auto; margin-right: 1; }
    PCADialog .opt-wide { width: 3fr; height: auto; margin-right: 1; }
    PCADialog .opt-narrow { width: 1fr; height: auto; }
    PCADialog #check-row Checkbox { width: auto; margin-right: 2; }
    PCADialog Input { margin-bottom: 0; }
    PCADialog #pca-error { color: $error; }
    """

    def __init__(
        self,
        params: Sequence[str],
        metrics: Sequence[str],
        initial: ChartSpec | None = None,
        default_higher: set[str] | None = None,
    ) -> None:
        super().__init__()
        self.params = list(params)
        self.metrics = list(metrics)
        self.initial = initial
        self.default_higher = set(default_higher or ())
        self._initial_params: list[FieldValue] = [_to_field_value(f) for f in initial.more] if initial else []
        self._options = _field_picker_options(self.params, self.metrics)
        seen = {val for _, val in self._options}
        for val in self._initial_params:
            if val not in seen:
                kind = "metric" if val[0] else "param"
                self._options.append((f"{field_name(val[1])}  [{kind}]", val))
                seen.add(val)
        self._obj_default = initial.y if initial else (self.metrics[0] if self.metrics else (self.params[0] if self.params else None))
        self._higher_default = initial.higher_is_better if initial else (self._obj_default in self.default_higher if self._obj_default else False)

    def compose(self) -> ComposeResult:
        o = self.initial.opts if self.initial else ChartOptions()
        font_text = "" if o.font_size is None else f"{o.font_size:.10g}"
        heading = "Edit PCA plot" if self.initial else "Add PCA plot"
        box = Vertical()
        box.border_title = plain_title(heading)
        with box:
            with VerticalScroll(id="fields"):
                yield Label("Parameters (tick at least 2):", id="params-label")
                yield MetricPicker(self._options, limit=MAX_CROSS_AXES, initial=self._initial_params, id="picker")
                with Horizontal(id="obj-row"):
                    with Vertical(classes="opt-wide"):
                        yield Label("Objective value (point color):")
                        yield _FieldPicker(
                            _metric_only_choices(self.metrics, self.params, self._obj_default or ""),
                            value=self._obj_default,
                            prefix="obj",
                            id="obj-picker",
                        )
                    with Vertical(classes="opt-narrow"):
                        yield Label("Font size:")
                        yield Input(font_text, placeholder=f"{DEFAULT_FONT_SIZE:g}", id="font-size")
                with Horizontal(id="label-row"):
                    with Vertical(classes="opt-col"):
                        yield Label("X-axis label:")
                        yield Input(o.xlabel, placeholder="auto", id="xlabel")
                    with Vertical(classes="opt-col"):
                        yield Label("Y-axis label:")
                        yield Input(o.ylabel, placeholder="auto", id="ylabel")
                with Horizontal(id="check-row"):
                    yield Checkbox("Higher is better", self._higher_default, id="higher")
                    yield Checkbox("Standardize (z-score)", True if self.initial is None else self.initial.standardize, id="standardize")
                    yield Checkbox("Grid", bool(self.initial and self.initial.opts.grid), id="grid")
                    yield Checkbox("High-res", bool(self.initial and self.initial.hires), id="hires")
            yield Static("", id="pca-error")
            with Horizontal(id="buttons"):
                yield Button("Apply" if self.initial else "Add PCA plot", variant="primary", id="ok")
                yield Button("Cancel", id="cancel")

    def on_mount(self) -> None:
        self._update_params_label()
        self.query_one("#filter", Input).focus()

    def _update_params_label(self) -> None:
        chosen = self.query_one("#picker", MetricPicker).chosen
        lbl = self.query_one("#params-label", Label)
        if not chosen:
            lbl.update("Parameters (tick at least 2):")
            return
        names = ", ".join(field_name(f) for _, f in chosen)
        if len(names) > 56:
            names = names[:55] + "…"
        lbl.update(plain(f"Parameters ({len(chosen)} selected: {names}):"))

    def on_metric_picker_changed(self, event: MetricPicker.Changed) -> None:
        self._error("")
        self._update_params_label()

    def _error(self, text: str) -> None:
        self.query_one("#pca-error", Static).update(plain(text))

    def _submit(self) -> None:
        chosen = self.query_one("#picker", MetricPicker).chosen
        if len(chosen) < 2:
            self._error("Tick at least two parameters for PCA.")
            return
        objective = self.query_one("#obj-picker", _FieldPicker).value
        if objective is None:
            self._error("Choose an objective value.")
            return
        fs = parse_font_size(self.query_one("#font-size", Input).value)
        if isinstance(fs, str):
            self._error(fs)
            return
        self.dismiss(
            ChartSpec(
                y=objective,
                kind=PCA,
                more=tuple(field for _, field in chosen),
                opts=ChartOptions(
                    grid=self.query_one("#grid", Checkbox).value,
                    xlabel=self.query_one("#xlabel", Input).value.strip(),
                    ylabel=self.query_one("#ylabel", Input).value.strip(),
                    font_size=fs,
                ),
                higher_is_better=self.query_one("#higher", Checkbox).value,
                standardize=self.query_one("#standardize", Checkbox).value,
                hires=self.query_one("#hires", Checkbox).value,
            )
        )
