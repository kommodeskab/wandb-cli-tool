"""Cross-run plots pane (used by SweepScreen's Plots tab)."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Callable, Sequence

from rich.text import Text
from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.widgets import OptionList, Static
from textual.widgets.option_list import Option

from ..api.models import RunSnapshot, SweepInfo
from ..charts import ChartLayout, ChartSpec, Panel
from ..crossplots import available_fields, metric_field
from ..plain import plain, plain_title
from .chart_editing import EDIT_ACTIONS, ChartEditing
from .chart_widgets import CHART_CLASS, ChartBase
from .cross_widgets import _CrossPlotBase, make_cross_chart_widget

if TYPE_CHECKING:
    from ..app import WandbCliApp


class CrossRunPlotsPane(ChartEditing, Vertical):
    """Panels on the left, cross-run plot widgets (Parallel Coordinates, Scatter, PCA) on the right."""

    DEFAULT_CSS = """
    CrossRunPlotsPane { height: 1fr; }
    CrossRunPlotsPane #panels { width: 30; height: 1fr; border: round $primary; }
    CrossRunPlotsPane #panels:focus { border: round $accent; }
    CrossRunPlotsPane #charts { width: 1fr; }
    CrossRunPlotsPane #status { color: $text-muted; padding: 0 1; }
    """
    empty_note = "Not enough parameters or metrics to plot across these runs."
    cross_run_only = True
    app: "WandbCliApp"

    def __init__(
        self,
        layout_key: str,
        default_panels_fn: Callable[[list[RunSnapshot]], list[Panel]],
        *,
        higher_key: str = "",
        default_log_fields: set[str] | None = None,
        sweep: SweepInfo | None = None,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self._cross_layout_key = layout_key
        self._default_panels_fn = default_panels_fn
        self._higher_key = higher_key
        self.sweep = sweep
        self.default_log_fields = set(default_log_fields or ())
        self.snapshots: list[RunSnapshot] = []
        self.ready = False
        self.metrics: list[str] = []
        self.system_metrics: list[str] = []
        self.tables: list = []
        self.images: list = []
        self.audios: list = []
        self.param_fields: tuple[str, ...] = ()
        self.metric_fields: tuple[str, ...] = ()
        self.higher_metrics: set[str] = set()
        self.chart_layout: ChartLayout | None = None
        self.selected = 0
        self._panel_labels: list[tuple[bool, str]] = []
        self._shown_panel: int | None = None
        self._render_lock = asyncio.Lock()
        self._status_extra = ""

    @property
    def panels(self) -> list[Panel]:
        return self.chart_layout.panels if self.chart_layout else []

    @property
    def _layout_key(self) -> str:
        return self._cross_layout_key

    def compose(self) -> ComposeResult:
        yield Static("Loading runs…", id="status")
        with Horizontal():
            yield OptionList(id="panels")
            yield VerticalScroll(id="charts")

    def on_mount(self) -> None:
        self.query_one("#panels", OptionList).border_title = plain_title("Panels")

    def _load_higher(self) -> set[str]:
        if not self._higher_key:
            return set()
        stored = self.app.preferences.get("compare_higher_is_better")
        names = stored.get(self._higher_key) if isinstance(stored, dict) else None
        return {metric_field(n) for n in names if isinstance(n, str)} if isinstance(names, list) else set()

    def _refresh_fields(self) -> None:
        params, metrics = available_fields(self.snapshots, self.sweep)
        self.param_fields = tuple(params)
        self.metric_fields = tuple(metrics)
        higher = self._load_higher()
        if self.sweep and self.sweep.metric_name:
            obj = metric_field(self.sweep.metric_name)
            if self.sweep.higher_is_better:
                higher.add(obj)
            else:
                higher.discard(obj)
        self.higher_metrics = higher
        if self.sweep:
            self.default_log_fields = {f"param:{p.name}" for p in self.sweep.parameters if p.is_log}

    async def set_snapshots(
        self,
        snapshots: Sequence[RunSnapshot],
        *,
        sweep: SweepInfo | None = None,
        focus_panels: bool = False,
        status_extra: str = "",
    ) -> None:
        async with self._render_lock:
            if not self.is_attached:
                return
            panel_name = self.panels[self.selected].name if self.panels else None
            focused = self.screen.focused
            focus_index = focused.index if isinstance(focused, ChartBase) else None
            shown_before = (
                list(self.panels[self.selected].charts)
                if (self.panels and self._shown_panel == self.selected)
                else []
            )

            self.snapshots = list(snapshots)
            if sweep is not None:
                self.sweep = sweep
            self._status_extra = status_extra
            self._refresh_fields()
            custom = self.chart_layout.custom if self.chart_layout else self.app.layout_store.load(self._layout_key)
            self.chart_layout = ChartLayout(self._default_panels_fn(self.snapshots), custom)
            self.selected = self.chart_layout.index_of(panel_name) if panel_name and self.panels else 0
            self.ready = True
            self._refresh_panel_list()
            self._update_status()

            new_charts = list(self.panels[self.selected].charts) if self.panels else []
            views = list(self.query(f".{CHART_CLASS}"))
            if (
                self._shown_panel == self.selected
                and new_charts == shown_before
                and views
                and self.panels
                and all(v.is_mounted for v in views)
            ):
                for view in views:
                    if isinstance(view, _CrossPlotBase):
                        view.show(self.snapshots)
            else:
                await self._show_panel_locked(focus=focus_index)
            if focus_panels and self.is_attached:
                self.query_one("#panels", OptionList).focus()

    def set_status_text(self, text: str) -> None:
        if self.is_attached:
            self.query_one("#status", Static).update(plain(text))

    def _update_status(self) -> None:
        if not self.is_attached:
            return
        self.screen.refresh_bindings()
        n = len(self.snapshots)
        parts = [f"{n} run{'s' * (n != 1)}", f"{len(self.param_fields)} params", f"{len(self.metric_fields)} metrics"]
        if self._status_extra:
            parts.append(self._status_extra)
        self.set_status_text("  ·  ".join(parts))

    def check_action(self, action: str, parameters: tuple) -> bool | None:
        if action in EDIT_ACTIONS:
            return self.check_chart_action(action)
        if action == "cycle_focus":
            return bool(self.ready and self.panels and self.panels[self.selected].charts)
        return True

    def _focused_chart(self) -> tuple[ChartSpec, int] | None:
        view = self.screen.focused
        return (view.spec, view.index) if isinstance(view, ChartBase) else None

    def _refresh_panel_list(self) -> None:
        options = self.query_one("#panels", OptionList)
        labels = [
            (bool(self.chart_layout and self.chart_layout.is_panel_pinned(i)), f"{p.name} ({len(p.charts)})")
            for i, p in enumerate(self.panels)
        ]
        if labels != self._panel_labels:
            self._panel_labels = labels
            options.clear_options()
            options.add_options(
                [
                    Option(Text.assemble(("★ ", "bold yellow"), text) if pinned else plain(text), id=str(i))
                    for i, (pinned, text) in enumerate(labels)
                ]
            )
        if self.panels:
            self.selected = min(self.selected, len(self.panels) - 1)
            options.highlighted = self.selected

    async def _show_panel(self, focus: int | None = None) -> None:
        async with self._render_lock:
            await self._show_panel_locked(focus=focus)

    async def _show_panel_locked(self, focus: int | None = None) -> None:
        if not self.is_attached:
            return
        self._shown_panel = self.selected
        container = self.query_one("#charts", VerticalScroll)
        await container.remove_children()
        if not self.is_attached:
            return
        if not self.panels:
            note = "No panels." if (self.chart_layout and self.chart_layout.is_customized) else self.empty_note
            await container.mount(Static(plain(note)))
            return
        panel = self.panels[self.selected]
        if not panel.charts:
            await container.mount(Static("No charts in this panel.", markup=False))
            return
        views = [make_cross_chart_widget(spec, i) for i, spec in enumerate(panel.charts)]
        for i, view in enumerate(views):
            if self.chart_layout and self.chart_layout.is_chart_pinned(self.selected, i):
                view.border_title = plain_title(f"★ {view.spec.title}")
        await container.mount_all(views)
        if not self.is_attached:
            return
        for view in views:
            view.show(self.snapshots)
        if focus is not None:
            views[min(focus, len(views) - 1)].focus()

    async def on_option_list_option_highlighted(self, event: OptionList.OptionHighlighted) -> None:
        if event.option_list.id != "panels" or not self.ready or not self.panels:
            return
        if event.option_index != self._shown_panel and 0 <= event.option_index < len(self.panels):
            self.selected = event.option_index
            await self._show_panel()
            if self.is_attached:
                self.screen.refresh_bindings()

    def on_option_list_option_selected(self, event: OptionList.OptionSelected) -> None:
        event.stop()
        self.action_focus_chart(0)

    def action_focus_chart(self, delta: int) -> None:
        views = list(self.query(f".{CHART_CLASS}"))
        if not views:
            return
        current = self.screen.focused
        index = current.index + delta if isinstance(current, ChartBase) else 0
        views[max(0, min(index, len(views) - 1))].focus()

    def action_cycle_focus(self, delta: int) -> None:
        stops = [self.query_one("#panels", OptionList), *self.query(f".{CHART_CLASS}")]
        current = self.screen.focused
        here = stops.index(current) if current in stops else 0
        stops[(here + delta) % len(stops)].focus()

    def action_focus_panels(self) -> None:
        self.query_one("#panels", OptionList).focus()

    def on__cross_plot_base_spec_changed(self, event: _CrossPlotBase.SpecChanged) -> None:
        event.stop()
        if self.chart_layout is not None and 0 <= event.view.index < len(self.panels[self.selected].charts):
            self.chart_layout.set_chart(self.selected, event.view.index, event.spec)
            self._save_layout()
