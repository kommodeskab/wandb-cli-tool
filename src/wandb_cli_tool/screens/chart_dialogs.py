"""Dialogs for adding and editing charts: pick a kind, then its details."""

from __future__ import annotations

from dataclasses import replace
from typing import Sequence

from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.events import Click, DescendantBlur, DescendantFocus, Key
from textual.message import Message
from textual.widgets import Button, Checkbox, Input, Label, OptionList, Select, SelectionList, Static
from textual.widgets.option_list import Option
from textual.widgets.selection_list import Selection

from ..audio import AudioInfo
from ..charts import (
    AUDIO, BAR, DEFAULT_FONT_SIZE, IMAGE, MAX_BAR_VALUES, PARALLEL, PCA, PLOT, SCATTER, TABLE,
    ChartOptions, ChartSpec, parse_font_size, parse_options, x_options,
)
from ..images import ImageInfo
from ..palette import MAX_SERIES
from ..plain import plain, plain_title
from ..tables import TableInfo
from .dialogs import CancellableDialog

Value = tuple[bool, str]  # (is a system metric, name)

def _x_choices(metrics: list[str], system: bool) -> list[tuple[str, str]]:
    """(label, value) x-axis choices; `XAxisPicker` shows the labels as literal text."""
    return x_options(metrics, system)


def metric_options(metrics: list[str], system_metrics: list[str]) -> list[tuple[str, Value]]:
    return [(m, (False, m)) for m in metrics] + [(f"{m}  [system]", (True, m)) for m in system_metrics]


def _metric_options_with(
    metrics: Sequence[str], system_metrics: Sequence[str], extra: Sequence[Value]
) -> list[tuple[str, Value]]:
    """Available metrics plus any `extra` values missing from the current run (shared charts)."""
    options = metric_options(list(metrics), list(system_metrics))
    seen = {value for _, value in options}
    for value in extra:
        if value not in seen:
            is_sys, name = value
            options.append((f"{name}  [system]" if is_sys else name, value))
            seen.add(value)
    return options


def _x_choices_with(metrics: Sequence[str], system: bool, current: str) -> list[tuple[str, str]]:
    """x-axis choices plus `current` when a shared chart uses a metric not logged in this run."""
    choices = _x_choices(list(metrics), system)
    if current not in {value for _, value in choices}:
        choices.append((current, current))
    return choices


def _key_choices(items: Sequence[TableInfo] | Sequence[ImageInfo] | Sequence[AudioInfo], current: str) -> list[tuple[object, str]]:
    choices = [(plain(item.label), item.key) for item in items]
    if current not in {value for _, value in choices}:
        choices.append((plain(current), current))
    return choices


def _refresh_order_list(
    order: OptionList, chosen: Sequence[Value], labels: dict[Value, str], highlight: int | None = None
) -> None:
    order.clear_options()
    order.add_options([Option(plain(f"{i + 1}. {labels[v]}")) for i, v in enumerate(chosen)])
    has_items = bool(chosen)
    order.display = has_items
    parent = order.parent
    if parent is not None:
        for lbl in parent.query("#order-label"):
            lbl.display = has_items
    if has_items:
        order.highlighted = highlight if highlight is not None else len(chosen) - 1


def _move_order_item(picker: "MetricPicker", order: OptionList, delta: int) -> int | None:
    if order.highlighted is None or not order.has_focus:
        return None
    return picker.move(order.highlighted, delta)


class ChartKindDialog(CancellableDialog):
    """First step of adding a chart: what kind? Enter picks, Esc cancels."""

    DEFAULT_CSS = """
    ChartKindDialog > Vertical { width: 84; height: auto; border: round $accent; padding: 1 2; background: $surface; }
    ChartKindDialog OptionList { height: auto; margin-top: 1; }
    """

    def __init__(
        self,
        plot_ok: bool,
        bar_ok: bool,
        table_ok: bool,
        image_ok: bool = False,
        audio_ok: bool = False,
        *,
        include_cross_run: bool = False,
        cross_run_only: bool = False,
        parallel_ok: bool = False,
        scatter_ok: bool = False,
        pca_ok: bool = False,
    ) -> None:
        super().__init__()
        self.cross_run_only = cross_run_only
        self.include_cross_run = include_cross_run or cross_run_only
        self.available = {
            PLOT: plot_ok, BAR: bar_ok, TABLE: table_ok, IMAGE: image_ok, AUDIO: audio_ok,
            PARALLEL: parallel_ok, SCATTER: scatter_ok, PCA: pca_ok,
        }
        self._order: list[str] = []
        if not cross_run_only:
            self._order.extend((PLOT, BAR, TABLE, IMAGE, AUDIO))
        if self.include_cross_run:
            self._order.extend((PARALLEL, SCATTER, PCA))

    def compose(self) -> ComposeResult:
        def option(kind: str, text: str, why_not: str) -> Option:
            ok = self.available[kind]
            return Option(text if ok else f"{text}  (not available: {why_not})", id=kind, disabled=not ok)

        items = {
            PLOT: ("Plot — one or more values against an x-axis", "this run has no metrics"),
            BAR: ("Bar chart — the latest value of several metrics, in the order you choose", "needs two or more metrics"),
            TABLE: ("Table — a wandb.Table logged by this run", "this run logged no tables"),
            IMAGE: ("Images — wandb.Images logged by this run, with a step slider", "this run logged no images"),
            AUDIO: ("Audio — wandb.Audio logged by this run, with a waveform and a player", "this run logged no audio"),
            PARALLEL: ("Parallel coordinates — parameter axes into a score axis colored bad to good", "needs parameters and metrics"),
            SCATTER: ("Scatter plot — two fields with optional regression, Pareto line and coloring", "needs two numeric fields"),
            PCA: ("PCA plot — 2D projection of checked parameters colored by objective", "needs two or more parameters and a metric"),
        }
        with Vertical():
            yield Label("What kind of chart?")
            yield OptionList(
                *[option(k, *items[k]) for k in self._order],
                id="kinds",
            )

    def on_mount(self) -> None:
        options = self.query_one("#kinds", OptionList)
        options.focus()
        options.highlighted = next((i for i, k in enumerate(self._order) if self.available[k]), 0)

    def on_option_list_option_selected(self, event: OptionList.OptionSelected) -> None:
        event.stop()
        self.dismiss(str(event.option.id))


class MetricPicker(Vertical):
    """A filterable multi-select list that remembers the ORDER things were picked in."""

    DEFAULT_CSS = """
    MetricPicker { height: auto; }
    MetricPicker SelectionList { height: 7; }
    """

    class Changed(Message):
        """The chosen set or its order changed."""

    class LimitReached(Message):
        """The user tried to pick more than `limit`."""

    def __init__(
        self,
        options: list[tuple[str, Value]],
        limit: int | None = None,
        initial: Sequence[Value] = (),
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self.options = options
        self.limit = limit
        self.chosen: list[Value] = list(initial)  # pick order

    FILTER_ID = "filter"
    CHOICES_ID = "choices"
    PLACEHOLDER = "Filter metrics… (Tab: go to the list, Space: tick)"

    def compose(self) -> ComposeResult:
        yield Input(placeholder=self.PLACEHOLDER, id=self.FILTER_ID)
        yield SelectionList(id=self.CHOICES_ID)

    def on_mount(self) -> None:
        self._fill()

    def _fill(self) -> None:
        needle = self.query_one(f"#{self.FILTER_ID}", Input).value.strip().lower()
        shown = [(label, value) for label, value in self.options if needle in label.lower()]
        choices = self.query_one(f"#{self.CHOICES_ID}", SelectionList)
        choices.clear_options()
        choices.add_options([Selection(plain(label), value, value in self.chosen) for label, value in shown])
        if shown:  # so Tab, then Space ticks the first match
            choices.highlighted = 0

    def on_input_changed(self, event: Input.Changed) -> None:
        event.stop()
        self._fill()

    def on_selection_list_selected_changed(self, event: SelectionList.SelectedChanged) -> None:
        """Keep `chosen` in step with the list: new ticks are appended (so it records the order
        they were picked in), unticked ones removed. Values hidden by the filter are left alone."""
        event.stop()
        choices = self.query_one(f"#{self.CHOICES_ID}", SelectionList)
        visible = {choices.get_option_at_index(i).value for i in range(choices.option_count)}
        if self._sync_ticks(choices, visible, list(choices.selected)):
            self.post_message(self.Changed())

    def _sync_ticks(self, choices: SelectionList, visible: set, selected: list) -> bool:
        """Bring `chosen` in line with the ticks; True if it changed."""
        changed = False
        for value in [v for v in self.chosen if v in visible and v not in selected]:
            self.chosen.remove(value)
            changed = True
        for value in selected:
            if value in self.chosen:
                continue
            if self.limit is not None and len(self.chosen) >= self.limit:
                choices.deselect(value)
                self.post_message(self.LimitReached())
            else:
                self.chosen.append(value)
                changed = True
        return changed

    def move(self, index: int, delta: int) -> int:
        """Move the chosen item at `index` up/down in the order; returns its new index."""
        new = max(0, min(len(self.chosen) - 1, index + delta))
        self.chosen.insert(new, self.chosen.pop(index))
        self.post_message(self.Changed())
        return new


class XAxisPicker(Vertical):
    """Filterable single-choice dropdown combobox: shows the selected name in the input,
    opens a filtered dropdown list as you type (or click / press ↓), and writes the chosen
    option back into the box."""

    DEFAULT_CSS = """
    XAxisPicker { height: auto; }
    XAxisPicker .combo-bar { height: auto; width: 1fr; }
    XAxisPicker .combo-bar Input { width: 1fr; }
    XAxisPicker .combo-arrow { width: 3; height: 3; content-align: center middle; color: $text-muted; }
    XAxisPicker .combo-list { display: none; height: auto; max-height: 8; border: tall $primary; margin-right: 3; }
    """
    FILTER_ID = "x-filter"
    CHOICES_ID = "x-choices"
    ARROW_ID = "x-arrow"
    PLACEHOLDER = "Type to filter…"

    class Changed(Message):
        """The selected option changed."""

    def __init__(self, choices: Sequence[tuple[str, str]], value: str | None = None, **kwargs) -> None:
        super().__init__(**kwargs)
        self.options: list[tuple[str, str]] = list(choices)
        values = [v for _, v in self.options]
        initial = value if value in values else (values[0] if values else None)
        self._value: str | None = initial
        self._committed_value: str | None = initial
        self._filtering = False
        self._expected_input_text: str | None = None
        self._shown_values: list[str] = []
        self.is_open = False

    def _label_for(self, value: str | None) -> str:
        if value is None:
            return ""
        return next((lbl for lbl, v in self.options if v == value), value)

    def compose(self) -> ComposeResult:
        with Horizontal(classes="combo-bar"):
            yield Input(value="", placeholder=self.PLACEHOLDER, id=self.FILTER_ID)
            yield Static("▾", id=self.ARROW_ID, classes="combo-arrow")
        yield OptionList(id=self.CHOICES_ID, classes="combo-list")

    def on_mount(self) -> None:
        self._sync_input_text()
        self._set_open(False)

    @property
    def value(self) -> str | None:
        """The chosen value, or None when cleared."""
        return self._value

    @value.setter
    def value(self, value: str | None) -> None:
        self._value = value
        self._committed_value = value
        self._filtering = False
        if self.is_mounted:
            self._sync_input_text()
            self._set_open(False)

    def set_choices(self, choices: Sequence[tuple[str, str]]) -> None:
        """Replace the choices, keeping the chosen one if it is still offered (else the first)."""
        self.options = list(choices)
        values = [v for _, v in self.options]
        if self._value not in values:
            self._value = values[0] if values else None
            self._committed_value = self._value
        if self.is_mounted:
            if not self._filtering:
                self._sync_input_text()
            if self.is_open:
                needle = self.query_one(f"#{self.FILTER_ID}", Input).value.strip().lower() if self._filtering else ""
                self._fill(needle)

    def _sync_input_text(self) -> None:
        inp = self.query_one(f"#{self.FILTER_ID}", Input)
        text = self._label_for(self._value)
        if inp.value != text:
            self._expected_input_text = text
            inp.value = text
        else:
            self._expected_input_text = None

    def _set_open(self, open_: bool) -> None:
        self.is_open = open_
        if not self.is_mounted:
            return
        self.query_one(f"#{self.CHOICES_ID}", OptionList).display = open_
        arrow = self.query_one(f"#{self.ARROW_ID}", Static)
        if open_:
            arrow.update("▴")
        else:
            arrow.update("▾")

    def open_dropdown(self) -> None:
        if not self.is_mounted:
            return
        needle = self.query_one(f"#{self.FILTER_ID}", Input).value.strip().lower() if self._filtering else ""
        self._set_open(True)
        self._fill(needle)

    def cancel_dropdown(self) -> None:
        self._filtering = False
        self._value = self._committed_value
        self._sync_input_text()
        self._set_open(False)
        self.query_one(f"#{self.FILTER_ID}", Input).focus()

    def _fill(self, needle: str = "") -> None:
        shown = [(lbl, val) for lbl, val in self.options if needle in lbl.lower()]
        self._shown_values = [val for _, val in shown]
        choices = self.query_one(f"#{self.CHOICES_ID}", OptionList)
        choices.clear_options()
        choices.add_options([Option(plain(lbl), id=str(i)) for i, (lbl, _) in enumerate(shown)])
        if shown:
            if not needle and self._value in self._shown_values:
                choices.highlighted = self._shown_values.index(self._value)
            else:
                choices.highlighted = 0

    def _pick_index(self, index: int | None) -> None:
        if index is None or not (0 <= index < len(self._shown_values)):
            return
        picked = self._shown_values[index]
        changed = picked != self._committed_value
        self._value = picked
        self._committed_value = picked
        self._filtering = False
        self._sync_input_text()
        self._set_open(False)
        self.query_one(f"#{self.FILTER_ID}", Input).focus()
        if changed:
            self.post_message(self.Changed())

    def on_click(self, event: Click) -> None:
        wid = getattr(event.widget, "id", None)
        if wid == self.ARROW_ID:
            event.stop()
            if self.is_open:
                self._set_open(False)
                self._filtering = False
                self._sync_input_text()
            else:
                self.query_one(f"#{self.FILTER_ID}", Input).focus()
                self.open_dropdown()
        elif wid == self.FILTER_ID:
            if not self.is_open:
                self.open_dropdown()

    def on_descendant_focus(self, event: DescendantFocus) -> None:
        if event.widget.id == self.FILTER_ID and not self.is_open and not self._filtering:
            inp = self.query_one(f"#{self.FILTER_ID}", Input)
            inp.select_all()

    def on_descendant_blur(self, event: DescendantBlur) -> None:
        if self.is_open:
            self.call_after_refresh(self._check_focus_left)

    def _check_focus_left(self) -> None:
        if not self.is_mounted or not self.is_open or self.has_focus_within:
            return
        if self._filtering:
            text = self.query_one(f"#{self.FILTER_ID}", Input).value.strip().lower()
            if not text:
                self._value = None
                self._committed_value = None
            else:
                exact = next((v for lbl, v in self.options if lbl.lower() == text or v.lower() == text), None)
                if exact is not None:
                    self._value = exact
                    self._committed_value = exact
                else:
                    self._value = self._committed_value
            self._filtering = False
            self._sync_input_text()
        self._set_open(False)

    def on_input_changed(self, event: Input.Changed) -> None:
        if event.input.id != self.FILTER_ID:
            return
        event.stop()
        if self._expected_input_text is not None and event.value == self._expected_input_text:
            self._expected_input_text = None
            return
        self._expected_input_text = None
        self._filtering = True
        needle = event.value.strip().lower()
        if not needle:
            self._value = None
        else:
            self._value = self._committed_value
        self._set_open(True)
        self._fill(needle)

    def on_input_submitted(self, event: Input.Submitted) -> None:
        if event.input.id != self.FILTER_ID:
            return
        event.stop()
        if self.is_open:
            choices = self.query_one(f"#{self.CHOICES_ID}", OptionList)
            self._pick_index(choices.highlighted)
        else:
            self.open_dropdown()

    def on_option_list_option_selected(self, event: OptionList.OptionSelected) -> None:
        if event.option_list.id != self.CHOICES_ID:
            return
        event.stop()
        self._pick_index(event.option_index)

    def on_key(self, event: Key) -> None:
        if event.key == "down":
            event.stop()
            event.prevent_default()
            if not self.is_open:
                self.open_dropdown()
            elif self._shown_values:
                choices = self.query_one(f"#{self.CHOICES_ID}", OptionList)
                cur = choices.highlighted if choices.highlighted is not None else -1
                choices.highlighted = min(len(self._shown_values) - 1, cur + 1)
        elif event.key == "up" and self.is_open:
            event.stop()
            event.prevent_default()
            if self._shown_values:
                choices = self.query_one(f"#{self.CHOICES_ID}", OptionList)
                cur = choices.highlighted if choices.highlighted is not None else 0
                choices.highlighted = max(0, cur - 1)
        elif event.key == "escape" and self.is_open:
            event.stop()
            event.prevent_default()
            self.cancel_dropdown()


class PlotDialog(CancellableDialog):
    """Add a plot: pick one or more metrics (up to 8), arrange draw priority (Ctrl+↑/↓), and pick the x-axis."""

    BINDINGS = [
        ("ctrl+up", "move(-1)", "Move up"),
        ("ctrl+down", "move(1)", "Move down"),
    ]
    DEFAULT_CSS = """
    PlotDialog > Vertical { width: 106; max-width: 96%; height: auto; max-height: 96%; border: round $accent; padding: 1 2 1 2; background: $surface; }
    PlotDialog #fields { height: auto; max-height: 76vh; }
    PlotDialog #fields Horizontal { height: auto; margin-top: 0; }
    PlotDialog #buttons { height: auto; margin-top: 1; }
    PlotDialog #order { height: auto; max-height: 10; margin-bottom: 0; }
    PlotDialog .opt-col { width: 1fr; height: auto; margin-right: 1; }
    PlotDialog .opt-wide { width: 2fr; height: auto; margin-right: 1; }
    PlotDialog .opt-narrow { width: 1fr; height: auto; }
    PlotDialog Input { margin-bottom: 0; }
    #plot-error { color: $error; }
    """

    def __init__(self, metrics: list[str], system_metrics: list[str]) -> None:
        super().__init__()
        self.metrics = metrics
        self.system_metrics = system_metrics
        self.options = metric_options(metrics, system_metrics)
        self.labels = {value: label for label, value in self.options}
        self._system_x = False
        self._cursor: int | None = None

    def compose(self) -> ComposeResult:
        box = Vertical()
        box.border_title = plain_title(f"Add a plot (at most {MAX_SERIES} values)")
        with box:
            with VerticalScroll(id="fields"):
                yield MetricPicker(self.options, limit=MAX_SERIES, id="picker")
                yield Label("Plot order (top draws on top; Ctrl+↑ / Ctrl+↓ moves):", id="order-label")
                yield OptionList(id="order")
                with Horizontal(id="axis-row"):
                    with Vertical(classes="opt-wide"):
                        yield Label("X-axis:")
                        yield XAxisPicker(_x_choices(self.metrics, False), id="x-picker")
                    with Vertical(classes="opt-wide"):
                        yield Label("X-axis label:")
                        yield Input("", placeholder="auto", id="xlabel")
                    with Vertical(classes="opt-wide"):
                        yield Label("Y-axis label:")
                        yield Input("", placeholder="auto", id="ylabel")
                    with Vertical(classes="opt-narrow"):
                        yield Label("Font size:")
                        yield Input("", placeholder=f"{DEFAULT_FONT_SIZE:g}", id="font-size")
                yield Checkbox("High-resolution image rendering", False, id="hires")
            yield Static("", id="plot-error")
            with Horizontal(id="buttons"):
                yield Button("Add plot", variant="primary", id="ok")
                yield Button("Cancel", id="cancel")

    def on_mount(self) -> None:
        self._refresh_order()
        self.query_one("#filter", Input).focus()

    def _error(self, text: str) -> None:
        self.query_one("#plot-error", Static).update(plain(text))

    def _refresh_order(self, highlight: int | None = None) -> None:
        _refresh_order_list(self.query_one("#order", OptionList), self.query_one("#picker", MetricPicker).chosen, self.labels, highlight)

    def on_metric_picker_limit_reached(self, event: MetricPicker.LimitReached) -> None:
        self._error(f"A plot can show at most {MAX_SERIES} values.")

    def on_metric_picker_changed(self, event: MetricPicker.Changed) -> None:
        self._error("")
        cursor, self._cursor = self._cursor, None
        self._refresh_order(cursor)
        chosen = self.query_one("#picker", MetricPicker).chosen
        system = any(is_system for is_system, _ in chosen)
        if system != self._system_x:  # system metrics only have time-based x-axes
            self._system_x = system
            self.query_one("#x-picker", XAxisPicker).set_choices(_x_choices(self.metrics, system))

    def action_move(self, delta: int) -> None:
        self._cursor = _move_order_item(self.query_one("#picker", MetricPicker), self.query_one("#order", OptionList), delta)

    def _submit(self) -> None:
        chosen = self.query_one("#picker", MetricPicker).chosen
        if not chosen:
            self._error("Tick at least one value.")
            return
        if len({is_system for is_system, _ in chosen}) > 1:
            self._error("Pick either run metrics or system metrics in one plot, not both.")
            return
        x = self.query_one("#x-picker", XAxisPicker).value
        if x is None:
            self._error("Choose an x-axis.")
            return
        fs = parse_font_size(self.query_one("#font-size", Input).value)
        if isinstance(fs, str):
            self._error(fs)
            return
        opts = ChartOptions(
            xlabel=self.query_one("#xlabel", Input).value.strip(),
            ylabel=self.query_one("#ylabel", Input).value.strip(),
            font_size=fs,
        )
        names = [name for _, name in chosen]
        self.dismiss(
            ChartSpec(
                names[0], x, chosen[0][0], PLOT, tuple(names[1:]), opts,
                hires=self.query_one("#hires", Checkbox).value,
            )
        )


class BarDialog(CancellableDialog):
    """Add a bar chart: tick the metrics, then arrange them (Ctrl+↑/↓ in the order list)."""

    BINDINGS = [
        ("ctrl+up", "move(-1)", "Move up"),
        ("ctrl+down", "move(1)", "Move down"),
    ]
    DEFAULT_CSS = """
    BarDialog > Vertical { width: 92; max-width: 96%; height: auto; max-height: 96%; border: round $accent; padding: 1 2 1 2; background: $surface; }
    BarDialog #fields { height: auto; max-height: 76vh; }
    BarDialog #buttons { height: auto; margin-top: 1; }
    BarDialog #order { height: auto; max-height: 10; margin-bottom: 0; }
    #bar-error { color: $error; }
    """

    def __init__(self, metrics: list[str], system_metrics: list[str]) -> None:
        super().__init__()
        self.options = metric_options(metrics, system_metrics)
        self.labels = {value: label for label, value in self.options}
        self._cursor: int | None = None  # where the order list's cursor should go after a move

    def compose(self) -> ComposeResult:
        box = Vertical()
        box.border_title = plain_title("Add a bar chart")
        with box:
            with VerticalScroll(id="fields"):
                yield MetricPicker(self.options, limit=MAX_BAR_VALUES, id="picker")
                yield Label("Bar order (Ctrl+↑ / Ctrl+↓ moves the highlighted one):", id="order-label")
                yield OptionList(id="order")
                yield Checkbox("Render as plot", id="as-plot")
            yield Static("", id="bar-error")
            with Horizontal(id="buttons"):
                yield Button("Add bar chart", variant="primary", id="ok")
                yield Button("Cancel", id="cancel")

    def on_mount(self) -> None:
        self._refresh_order()
        self.query_one("#filter", Input).focus()

    def _error(self, text: str) -> None:
        self.query_one("#bar-error", Static).update(plain(text))

    def _refresh_order(self, highlight: int | None = None) -> None:
        _refresh_order_list(self.query_one("#order", OptionList), self.query_one("#picker", MetricPicker).chosen, self.labels, highlight)

    def on_metric_picker_changed(self, event: MetricPicker.Changed) -> None:
        self._error("")
        cursor, self._cursor = self._cursor, None  # a move keeps the cursor on the moved item
        self._refresh_order(cursor)

    def on_metric_picker_limit_reached(self, event: MetricPicker.LimitReached) -> None:
        self._error(f"A bar chart can show at most {MAX_BAR_VALUES} values.")

    def action_move(self, delta: int) -> None:
        self._cursor = _move_order_item(self.query_one("#picker", MetricPicker), self.query_one("#order", OptionList), delta)
        # the list is redrawn by on_metric_picker_changed, which uses self._cursor

    def _submit(self) -> None:
        chosen = self.query_one("#picker", MetricPicker).chosen
        if len(chosen) < 2:
            self._error("Pick at least two values. A single value is better shown as a number.")
        else:
            names = [name for _, name in chosen]
            self.dismiss(
                ChartSpec(names[0], kind=BAR, more=tuple(names[1:]), as_plot=self.query_one("#as-plot", Checkbox).value)
            )


class KeyPickerDialog(CancellableDialog):
    """Pick one key from a dropdown and add a chart of `kind` for it (tables, images)."""

    DEFAULT_CSS = """
    KeyPickerDialog > Vertical { width: 76; height: auto; border: round $accent; padding: 1 2; background: $surface; }
    """
    heading = ""
    ok_label = ""
    select_id = ""
    kind = ""

    def __init__(self, options: list[tuple[object, str]]) -> None:
        super().__init__()
        self._options = options

    def compose(self) -> ComposeResult:
        with Vertical():
            yield Label(self.heading, markup=False)
            yield Select(self._options, allow_blank=False, id=self.select_id)
            with Horizontal():
                yield Button(self.ok_label, variant="primary", id="ok")
                yield Button("Cancel", id="cancel")

    def on_mount(self) -> None:
        self.query_one(f"#{self.select_id}", Select).focus()

    def _submit(self) -> None:
        self.dismiss(ChartSpec(str(self.query_one(f"#{self.select_id}", Select).value), kind=self.kind))


class TableDialog(KeyPickerDialog):
    """Pick one of the wandb.Tables the run logged."""

    heading = "Add a table (the latest version of the one you pick is shown):"
    ok_label, select_id, kind = "Add table", "table", TABLE

    def __init__(self, tables: list[TableInfo]) -> None:
        super().__init__([(plain(t.label), t.key) for t in tables])


class ImageDialog(KeyPickerDialog):
    """Pick one of the keys under which the run logged images."""

    heading = "Add images (browse the steps with a slider; the newest step is shown first):"
    ok_label, select_id, kind = "Add images", "image-key", IMAGE

    def __init__(self, images: list[ImageInfo]) -> None:
        super().__init__([(plain(i.label), i.key) for i in images])


class AudioDialog(KeyPickerDialog):
    """Pick one of the keys under which the run logged audio."""

    heading = "Add audio (browse the steps with a slider; the newest step is shown first):"
    ok_label, select_id, kind = "Add audio", "audio-key", AUDIO

    def __init__(self, audios: list[AudioInfo]) -> None:
        super().__init__([(plain(a.label), a.key) for a in audios])


class ChartOptionsDialog(CancellableDialog):
    """Edit how a chart is built and drawn (metrics, x-axis / order / key, and axis options)."""

    BINDINGS = [
        ("ctrl+up", "move(-1)", "Move up"),
        ("ctrl+down", "move(1)", "Move down"),
    ]
    DEFAULT_CSS = """
    ChartOptionsDialog > Vertical { width: 108; max-width: 96%; height: auto; max-height: 96%; border: round $accent; padding: 1 2 1 2; background: $surface; }
    ChartOptionsDialog #fields { height: auto; max-height: 76vh; }
    ChartOptionsDialog #fields Horizontal { height: auto; margin-top: 0; }
    ChartOptionsDialog #buttons { height: auto; margin-top: 1; }
    ChartOptionsDialog #order { height: auto; max-height: 8; margin-bottom: 0; }
    ChartOptionsDialog #opts-row, ChartOptionsDialog #x-row { height: auto; margin-top: 0; }
    ChartOptionsDialog .opt-col { width: 1fr; height: auto; margin-right: 1; }
    ChartOptionsDialog .opt-wide { width: 2fr; height: auto; margin-right: 1; }
    ChartOptionsDialog #log-row { height: auto; margin-bottom: 0; }
    ChartOptionsDialog #log-row Checkbox { width: auto; margin-right: 2; }
    ChartOptionsDialog Input { margin-bottom: 0; }
    ChartOptionsDialog #options-error { color: $error; }
    """

    def __init__(
        self,
        spec: ChartSpec,
        metrics: Sequence[str] = (),
        system_metrics: Sequence[str] = (),
        tables: Sequence[TableInfo] = (),
        images: Sequence[ImageInfo] = (),
        audios: Sequence[AudioInfo] = (),
    ) -> None:
        super().__init__()
        self.spec = spec
        self.audios = list(audios)
        self.kind = spec.kind
        self.is_bar = spec.kind == BAR
        self.metrics = list(metrics)
        self.system_metrics = list(system_metrics)
        self.tables = list(tables)
        self.images = list(images)
        self._system_x = spec.system
        self._cursor: int | None = None
        if self.kind == PLOT:
            self._initial: list[Value] = [(spec.system, m) for m in spec.series]
            self._picker_options = _metric_options_with(self.metrics, self.system_metrics, self._initial)
            self._labels = {value: label for label, value in self._picker_options}
        elif self.kind == BAR:
            metric_set, system_set = set(self.metrics), set(self.system_metrics)
            self._initial = [(m not in metric_set and m in system_set, m) for m in spec.series]
            self._picker_options = _metric_options_with(self.metrics, self.system_metrics, self._initial)
            self._labels = {value: label for label, value in self._picker_options}

    def compose(self) -> ComposeResult:
        o = self.spec.opts

        def text(v: float | None) -> str:
            return "" if v is None else f"{v:.10g}"

        heading = {
            PLOT: f"Plot options: {', '.join(self.spec.series)}",
            BAR: f"Bar chart options: {', '.join(self.spec.series)}",
            TABLE: f"Table options: {self.spec.y}",
            IMAGE: f"Image options: {self.spec.y}",
            AUDIO: f"Audio options: {self.spec.y}",
        }[self.kind]
        box = Vertical()
        box.border_title = plain_title(heading)  # in the border, so scrolling never hides it
        with box:
          with VerticalScroll(id="fields"):
            if self.kind == TABLE:
                yield Label("Table:")
                yield Select(_key_choices(self.tables, self.spec.y), value=self.spec.y, allow_blank=False, id="table")
            elif self.kind == IMAGE:
                yield Label("Image key:")
                yield Select(_key_choices(self.images, self.spec.y), value=self.spec.y, allow_blank=False, id="image-key")
            elif self.kind == AUDIO:
                yield Label("Audio key:")
                yield Select(_key_choices(self.audios, self.spec.y), value=self.spec.y, allow_blank=False, id="audio-key")
            elif self.kind == PLOT:
                yield MetricPicker(self._picker_options, limit=MAX_SERIES, initial=self._initial, id="picker")
                yield Label("Plot order (top draws on top; Ctrl+↑ / Ctrl+↓ moves):", id="order-label")
                yield OptionList(id="order")
                with Horizontal(id="x-row"):
                    with Vertical(classes="opt-wide"):
                        yield Label("X-axis:")
                        yield XAxisPicker(
                            _x_choices_with(self.metrics, self.spec.system, self.spec.x), self.spec.x, id="x-picker",
                        )
                    with Vertical(classes="opt-wide"):
                        yield Label("X-axis label:")
                        yield Input(o.xlabel, placeholder="auto", id="xlabel")
                    with Vertical(classes="opt-wide"):
                        yield Label("Y-axis label:")
                        yield Input(o.ylabel, placeholder="auto", id="ylabel")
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
                        yield Label("Smooth")
                        yield Input(text(o.smooth or None), placeholder="0–0.99", id="smooth")
                    with Vertical(classes="opt-col"):
                        yield Label("Font size")
                        yield Input(text(o.font_size), placeholder=f"{DEFAULT_FONT_SIZE:g}", id="font-size")
                with Horizontal(id="log-row"):
                    yield Checkbox("Log y-axis", o.logy, id="logy")
                    yield Checkbox("Log x-axis", o.logx, id="logx")
                    yield Checkbox("Grid", o.grid, id="grid")
                    yield Checkbox("High-res", self.spec.hires, id="hires")
            else:  # BAR
                yield MetricPicker(self._picker_options, limit=MAX_BAR_VALUES, initial=self._initial, id="picker")
                yield Label("Bar order (Ctrl+↑ / Ctrl+↓ moves the highlighted one):", id="order-label")
                yield OptionList(id="order")
                yield Checkbox("Render as plot", self.spec.as_plot, id="as-plot")
                with Horizontal(id="opts-row"):
                    with Vertical(classes="opt-col"):
                        yield Label("Axis min")
                        yield Input(text(o.ymin), placeholder="auto", id="ymin")
                    with Vertical(classes="opt-col"):
                        yield Label("Axis max")
                        yield Input(text(o.ymax), placeholder="auto", id="ymax")
          if self.kind in (PLOT, BAR):
              yield Static("", id="options-error")
          with Horizontal(id="buttons"):
              yield Button("Apply", variant="primary", id="ok")
              if self.kind in (PLOT, BAR):
                  yield Button("Back to defaults", id="reset")
              yield Button("Cancel", id="cancel")

    def on_mount(self) -> None:
        if self.kind in (PLOT, BAR):
            self._refresh_order()
        target = {TABLE: "#table", IMAGE: "#image-key", AUDIO: "#audio-key"}.get(self.kind, "#ymin")
        self.query_one(target).focus()

    def _error(self, message: str) -> None:
        if self.kind in (PLOT, BAR):
            self.query_one("#options-error", Static).update(plain(message))

    def _refresh_order(self, highlight: int | None = None) -> None:
        _refresh_order_list(self.query_one("#order", OptionList), self.query_one("#picker", MetricPicker).chosen, self._labels, highlight)

    def on_metric_picker_changed(self, event: MetricPicker.Changed) -> None:
        self._error("")
        if self.kind in (PLOT, BAR):
            cursor, self._cursor = self._cursor, None
            self._refresh_order(cursor)
        if self.kind != PLOT:
            return
        chosen = self.query_one("#picker", MetricPicker).chosen
        system = any(is_system for is_system, _ in chosen)
        if system != self._system_x:
            self._system_x = system
            self.query_one("#x-picker", XAxisPicker).set_choices(_x_choices(self.metrics, system))

    def on_metric_picker_limit_reached(self, event: MetricPicker.LimitReached) -> None:
        limit = MAX_BAR_VALUES if self.is_bar else MAX_SERIES
        what = "bar chart" if self.is_bar else "plot"
        self._error(f"A {what} can show at most {limit} values.")

    def action_move(self, delta: int) -> None:
        if self.kind not in (PLOT, BAR):
            return
        self._cursor = _move_order_item(self.query_one("#picker", MetricPicker), self.query_one("#order", OptionList), delta)

    def on_button_pressed(self, event: Button.Pressed) -> None:
        # Textual also runs CancellableDialog's handler (OK / cancel); only Reset is ours, so it
        # must keep that one from running (and from dismissing the screen twice).
        if event.button.id == "reset":
            event.prevent_default()
            event.stop()
            self.dismiss(replace(self.spec, opts=ChartOptions(), hires=False))

    def on_input_submitted(self, event: Input.Submitted) -> None:
        if event.input.id in ("xmin", "xmax", "ymin", "ymax", "smooth", "xlabel", "ylabel", "font-size"):
            event.stop()
            self._submit()

    def _submit(self) -> None:
        if self.kind == TABLE:
            self.dismiss(ChartSpec(str(self.query_one("#table", Select).value), kind=TABLE))
            return
        if self.kind == IMAGE:
            self.dismiss(ChartSpec(str(self.query_one("#image-key", Select).value), kind=IMAGE))
            return
        if self.kind == AUDIO:
            self.dismiss(ChartSpec(str(self.query_one("#audio-key", Select).value), kind=AUDIO))
            return
        chosen = self.query_one("#picker", MetricPicker).chosen
        if self.kind == PLOT:
            if not chosen:
                self._error("Tick at least one value.")
                return
            if len({is_system for is_system, _ in chosen}) > 1:
                self._error("Pick either run metrics or system metrics in one plot, not both.")
                return
            smooth = self.query_one("#smooth", Input).value
            logy, logx = self.query_one("#logy", Checkbox).value, self.query_one("#logx", Checkbox).value
            result = parse_options(
                self.query_one("#ymin", Input).value, self.query_one("#ymax", Input).value, smooth, logy, logx,
                self.query_one("#xmin", Input).value, self.query_one("#xmax", Input).value,
                self.query_one("#grid", Checkbox).value,
                xlabel=self.query_one("#xlabel", Input).value,
                ylabel=self.query_one("#ylabel", Input).value,
                font_size=self.query_one("#font-size", Input).value,
            )
            if isinstance(result, str):
                self._error(result)
                return
            x = self.query_one("#x-picker", XAxisPicker).value
            if x is None:
                self._error("Choose an x-axis.")
                return
            names = [name for _, name in chosen]
            self.dismiss(
                ChartSpec(
                    names[0], x, chosen[0][0], PLOT, tuple(names[1:]), result,
                    hires=self.query_one("#hires", Checkbox).value,
                )
            )
            return
        if len(chosen) < 2:
            self._error("Pick at least two values. A single value is better shown as a number.")
            return
        result = parse_options(
            self.query_one("#ymin", Input).value, self.query_one("#ymax", Input).value, "", False, False,
        )
        if isinstance(result, str):
            self._error(result)
            return
        names = [name for _, name in chosen]
        self.dismiss(
            ChartSpec(names[0], kind=BAR, more=tuple(names[1:]), opts=result, as_plot=self.query_one("#as-plot", Checkbox).value)
        )
