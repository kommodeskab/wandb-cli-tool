"""Sweep monitoring screen: Runs (with Objective column), Plots (Parallel Coordinates, PCA, Scatter),
and Overview (facts, true best run, config tree, Pause/Resume/Cancel controls)."""

from __future__ import annotations

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING, Any

from rich.table import Table
from rich.text import Text
from textual import work
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Vertical, VerticalScroll
from textual.screen import Screen
from textual.widgets import DataTable, Header, Input, Label, OptionList, Static, TabbedContent, TabPane, Tree
from textual.widgets.option_list import Option

from ..api.models import RunInfo, RunRef, RunSnapshot, SweepInfo
from ..compare import MAX_RUNS
from ..crossplots import assign_run_indices
from ..formatting import fmt_duration, fmt_time, truncate_middle, truncate_note
from ..layout_store import project_key
from ..pins import Pins, pinned_first
from ..plain import plain
from ..runsort import natural_key, status_rank
from ..sweeps import best_sweep_run, build_sweep_panels
from .chart_editing import EDIT_ACTIONS
from .compare import CompareScreen
from .config import populate as populate_config_tree
from .cross_plots import CrossRunPlotsPane
from .dialogs import CancellableDialog, ConfirmDialog, DeleteRunsDialog, GroupDialog, NoteDialog, RunActionsDialog, TagsDialog
from .filterinput import FilterInput
from .keybar import KeyBar
from .run import RunScreen
from .runs import BULK_WORKERS, MAX_NOTE_CHARS, MAX_RUN_NAME_CHARS, STATE_STYLES

if TYPE_CHECKING:
    from ..app import WandbCliApp

WATCH_SECONDS = 30
SWEEP_STATE_STYLES = {
    "RUNNING": "bold green",
    "PAUSED": "yellow",
    "FINISHED": "",
    "CANCELED": "red",
    "PENDING": "cyan",
}
SWEEP_RUN_COLUMNS = ("Run", "Status", "Objective", "Started", "Run time", "Group", "Tags", "Note", "ID")
HEADER_TO_KEY = {
    "Run": "name",
    "Status": "status",
    "Objective": "objective",
    "Started": "started",
    "Run time": "runtime",
    "Group": "group",
    "Tags": "tags",
    "Note": "note",
    "ID": "id",
}
_SWEEP_SORT_OPTIONS = (
    ("objective", "Objective"),
    ("started", "Started"),
    ("runtime", "Run time"),
    ("status", "Status"),
    ("name", "Run"),
    ("group", "Group"),
    ("tags", "Tags"),
    ("note", "Note"),
    ("id", "ID"),
)


class SweepSortDialog(CancellableDialog):
    """Pick what to sort the sweep's runs by. Picking the current column reverses it."""

    DEFAULT_CSS = """
    SweepSortDialog > Vertical { width: 52; height: auto; border: round $accent; padding: 1 2; background: $surface; }
    SweepSortDialog OptionList { height: auto; margin-top: 1; }
    """

    def __init__(self, current_col: str, descending: bool, has_objective: bool) -> None:
        super().__init__()
        self.current_col = current_col
        self.descending = descending
        self.options = [
            (col, label) for col, label in _SWEEP_SORT_OPTIONS if has_objective or col != "objective"
        ]

    def compose(self) -> ComposeResult:
        def item_label(col: str, name: str) -> Text:
            arrow = ("  ↓" if self.descending else "  ↑") if col == self.current_col else ""
            return Text(name + arrow, style="bold" if arrow else "")

        with Vertical():
            yield Label("Sort sweep runs by")
            yield OptionList(*[Option(item_label(c, n), id=c) for c, n in self.options], id="sort-columns")

    def on_mount(self) -> None:
        options = self.query_one("#sort-columns", OptionList)
        options.focus()
        cols = [c for c, _ in self.options]
        if self.current_col in cols:
            options.highlighted = cols.index(self.current_col)

    def on_option_list_option_selected(self, event: OptionList.OptionSelected) -> None:
        event.stop()
        self.dismiss(str(event.option.id))

    def _submit(self) -> None:
        options = self.query_one("#sort-columns", OptionList)
        if options.highlighted is not None and 0 <= options.highlighted < len(self.options):
            self.dismiss(self.options[options.highlighted][0])
        else:
            self.dismiss(None)


class SweepScreen(Screen):
    """Monitor one W&B sweep across 3 tabs: Runs, Plots, Overview."""

    BINDINGS = [
        Binding("escape", "back", "Back"),
        Binding("1", "tab('runs')", "Runs"),
        Binding("2", "tab('plots')", "Plots"),
        Binding("3", "tab('overview')", "Overview"),
        Binding("slash", "filter", "Filter"),
        Binding("r", "reload", "Refresh"),
        Binding("s", "sort", "Sort"),
        Binding("b", "open_best_run", "Best run"),
        Binding("space", "toggle_select", "Select run"),
        Binding("ctrl+a", "select_shown", "Select all shown", key_display="Ctrl+A"),
        Binding("c", "compare", "Compare selected"),
        Binding("u", "clear_selection", "Clear selection"),
        Binding("p", "pin", "Pin"),
        Binding("a", "actions", "Actions"),
        Binding("n", "new_panel", "New panel"),
        Binding("o", "sweep_o", "Open in browser"),
        Binding("delete", "delete_item", "Delete chart"),
        Binding("backspace", "delete_item", "Delete chart", show=False),
        Binding("d", "reset_layout", "Default layout"),
        Binding("y", "copy_id", "Copy ID"),
        Binding("w", "toggle_full_names", "Full names"),
        Binding("P", "pause_sweep", "Pause sweep"),
        Binding("R", "resume_sweep", "Resume sweep"),
        Binding("C", "cancel_sweep", "Cancel sweep"),
        Binding("tab", "cycle_focus(1)", "Next chart"),
        Binding("shift+tab", "cycle_focus(-1)", "Previous", show=False),
        Binding("right", "focus_chart(0)", "Charts", show=False),
    ]
    DEFAULT_CSS = """
    #tabs { height: 1fr; }
    SweepScreen TabPane { height: 1fr; padding: 0; }
    #runs-status { color: $text-muted; padding: 0 1; }
    #sweep-filter { display: none; margin: 0 1; }
    #sweep-runs { height: 1fr; }
    #plots-view { height: 1fr; }
    #overview-scroll { height: 1fr; padding: 1; }
    #sweep-facts { padding-bottom: 1; }
    #sweep-config { height: auto; }
    """
    app: "WandbCliApp"

    def __init__(self, entity: str, project: str, sweep_id: str, sweep_name: str = "") -> None:
        super().__init__()
        self.entity = entity
        self.project = project
        self.sweep_id = sweep_id
        self.sweep_name = sweep_name or sweep_id
        self.sweep_info: SweepInfo | None = None
        self.snapshots: list[RunSnapshot] = []
        self._by_id: dict[str, RunSnapshot] = {}
        self.ready = False
        self.selected: list[str] = []
        self.filter_text = ""
        self.pinned: list[str] = []
        self.full_names = False
        self._sort_col = "objective"
        self._sort_desc = True
        self._watching = False
        self._best_id: str | None = None
        self._plots_sync_key: tuple[Any, ...] | None = None

    @property
    def active_tab(self) -> str:
        try:
            return (self.query_one("#tabs", TabbedContent).active or "").removesuffix("-pane")
        except Exception:
            return "runs"

    @property
    def plots_pane(self) -> CrossRunPlotsPane:
        return self.query_one("#plots-view", CrossRunPlotsPane)

    def compose(self) -> ComposeResult:
        yield Header()
        with TabbedContent(initial="runs-pane", id="tabs"):
            with TabPane("Runs", id="runs-pane"):
                yield Static("Loading sweep…", id="runs-status")
                yield FilterInput(placeholder="Filter: name, status, group, tag, note or id", id="sweep-filter")
                yield DataTable(id="sweep-runs", cursor_type="row", zebra_stripes=True)
            with TabPane("Plots", id="plots-pane"):
                yield CrossRunPlotsPane(
                    f"sweep:{self.entity}/{self.project}/{self.sweep_id}",
                    lambda snaps: build_sweep_panels(self.sweep_info, snaps) if self.sweep_info else [],
                    higher_key=project_key(self.entity, self.project),
                    id="plots-view",
                )
            with TabPane("Overview", id="overview-pane"):
                with VerticalScroll(id="overview-scroll"):
                    yield Static("Loading sweep…", id="sweep-facts")
                    yield Tree("sweep config", id="sweep-config")
        yield KeyBar()

    def on_mount(self) -> None:
        self.title = f"Sweep — {self.sweep_name}"
        self.sub_title = f"{self.entity}/{self.project}/{self.sweep_id}"
        self.pins = Pins(self.app.preferences, project_key(self.entity, self.project))
        self.pinned = self.pins.get("runs")
        self.full_names = bool(self.app.preferences.get("runs_full_names", False))
        table = self.query_one("#sweep-runs", DataTable)
        for col in SWEEP_RUN_COLUMNS:
            table.add_column(plain(col), key=col)
        table.focus()
        self.set_interval(WATCH_SECONDS, self._watch_tick)
        self.load()

    def action_tab(self, name: str) -> None:
        self.query_one("#tabs", TabbedContent).active = f"{name}-pane"

    async def on_tabbed_content_tab_activated(self, event: TabbedContent.TabActivated) -> None:
        event.stop()
        tab = self.active_tab
        if tab == "runs":
            self.query_one("#sweep-runs", DataTable).focus()
        elif tab == "plots":
            if self.ready:
                await self._sync_plots_pane()
            if self.plots_pane.is_attached and self.plots_pane.ready:
                self.query_one("#panels").focus()
        elif tab == "overview":
            self.query_one("#overview-scroll").focus()
        self.refresh_bindings()

    def check_action(self, action: str, parameters: tuple) -> bool | None:
        tab = self.active_tab
        state = (self.sweep_info.state or "").upper() if self.sweep_info else ""
        if action == "pause_sweep":
            return state == "RUNNING"
        if action == "resume_sweep":
            return state == "PAUSED"
        if action == "cancel_sweep":
            return state in ("RUNNING", "PAUSED", "PENDING")
        if action in ("toggle_select", "select_shown", "toggle_full_names", "filter", "sort"):
            return tab == "runs"
        if action == "open_best_run":
            return tab in ("runs", "overview") and self._best_id is not None and self._best_id in self._by_id
        if action == "compare":
            return tab == "runs" and len(self.selected) >= 2
        if action == "clear_selection":
            return tab in ("runs", "plots") and bool(self.selected)
        if action == "actions":
            if tab == "plots":
                return self.plots_pane.check_chart_action("add_chart")
            return tab == "runs" and bool(self._targets())
        if action == "copy_id":
            return tab == "overview" or (tab == "runs" and self._cursor_run_id() is not None)
        if action == "pin":
            if tab == "plots":
                return self.plots_pane.check_chart_action("pin_item")
            return tab == "runs" and bool(self._targets())
        if action == "sweep_o":
            if tab == "plots":
                return self.plots_pane.check_chart_action("chart_options")
            return True
        if action in ("new_panel", "delete_item", "reset_layout", "cycle_focus", "focus_chart", "focus_panels"):
            return tab == "plots" and self.plots_pane.check_action(action, parameters)
        return True

    def key_label(self, action: str) -> str | None:
        tab = self.active_tab
        if action == "sweep_o":
            return "Chart options" if tab == "plots" else "Open in browser"
        if action == "pin" and tab == "plots":
            return self.plots_pane.chart_key_label("pin_item")
        if action == "delete_item" and tab == "plots":
            return self.plots_pane.chart_key_label("delete_item")
        if action == "actions":
            return "Add chart" if tab == "plots" else "Actions"
        return None

    def toggle_state(self, action: str) -> bool | None:
        return self.full_names if action == "toggle_full_names" and self.active_tab == "runs" else None

    # ---- loading & watching -----------------------------------------------------------
    @work(thread=True, exclusive=True, group="load")
    def load(self) -> None:
        client = self.app.client
        try:
            with ThreadPoolExecutor(max_workers=2) as pool:
                info_job = pool.submit(client.sweep_details, self.entity, self.project, self.sweep_id)
                runs_job = pool.submit(lambda: list(client.iter_run_snapshots(self.entity, self.project, sweep_id=self.sweep_id)))
                info = info_job.result()
                snaps = [s for s in runs_job.result() if (self.entity, self.project, s.info.id) not in self.app.deleted_runs]
        except Exception as exc:
            self.app.call_from_thread(self._load_failed, str(exc))
            return
        self.app.call_from_thread(self._loaded, info, snaps)

    def _load_failed(self, message: str) -> None:
        if not self.is_attached:
            return
        if self._watching:
            self._watching = False
            self._update_runs_status()
            return
        self.query_one("#runs-status", Static).update(plain(f"Error: {message}"))
        self.query_one("#sweep-facts", Static).update(plain(f"Error: {message}"))

    async def _loaded(self, info: SweepInfo, snaps: list[RunSnapshot]) -> None:
        if not self.is_attached:
            return
        before_states = {s.info.id: s.info.state for s in self.snapshots}
        first_load = not self.ready
        self.sweep_info = info
        self.sweep_name = info.name
        self.title = f"Sweep — {info.name}"
        self.snapshots = assign_run_indices(snaps)
        self._by_id = {s.info.id: s for s in self.snapshots}
        if first_load:
            self._sort_col = "objective" if info.metric_name else "started"
            self._sort_desc = info.higher_is_better if info.metric_name else True
        best = best_sweep_run(self.snapshots, info.metric_name, info.higher_is_better)
        self._best_id = best[0].id if best else None
        self.ready = True
        self._prune_selection()
        self._render_runs()
        self._render_overview(best)
        if self._watching:
            self._watching = False
            self._announce_changes(before_states, self.snapshots)
        await self._sync_plots_pane(force=True)
        self.refresh_bindings()

    def _plots_snapshots(self) -> tuple[list[RunSnapshot], str]:
        state_text = f"sweep {self.sweep_info.state.lower()}" if (self.sweep_info and self.sweep_info.state) else ""
        if self.selected:
            chosen = [self._by_id[k] for k in self.selected if k in self._by_id]
            sel_text = f"{len(chosen)} selected of {len(self.snapshots)} runs"
            extra = "  ·  ".join(p for p in (sel_text, state_text) if p)
            return chosen, extra
        return self.snapshots, state_text

    async def _sync_plots_pane(self, *, force: bool = False) -> None:
        snaps, extra = self._plots_snapshots()
        sync_key = (id(self.snapshots), tuple(self.selected), self.sweep_info, extra)
        if not force and self._plots_sync_key == sync_key and self.plots_pane.ready:
            return
        self._plots_sync_key = sync_key
        await self.plots_pane.set_snapshots(snaps, sweep=self.sweep_info, status_extra=extra)

    def _watch_tick(self) -> None:
        if self.app.screen is not self or self._watching or not self.ready:
            return
        sweep_running = bool(self.sweep_info and (self.sweep_info.state or "").upper() == "RUNNING")
        any_run_running = any(s.info.state == "running" for s in self.snapshots)
        if sweep_running or any_run_running:
            self._watching = True
            self.load()

    def _announce_changes(self, before: dict[str, str], fresh: list[RunSnapshot]) -> None:
        news = []
        for s in fresh:
            old, new = before.get(s.info.id), s.info.state
            if old == "running" and new != "running":
                news.append((f"{s.info.name} {new}", "information" if new == "finished" else "warning"))
            elif old is None and before and new == "running":
                news.append((f"{s.info.name} started", "information"))
        for text, severity in news[:5]:
            self.notify(text, severity=severity)
        if any(sev == "warning" for _, sev in news):
            self.app.bell()

    def action_reload(self) -> None:
        if self.is_attached:
            self.query_one("#runs-status", Static).update("Refreshing…")
            self.load()

    # ---- runs table -------------------------------------------------------------------
    def _objective_name(self) -> str:
        return self.sweep_info.metric_name if self.sweep_info else ""

    def _matches(self, snap: RunSnapshot) -> bool:
        r = snap.info
        haystack = "\n".join((r.name, r.state, r.group, ", ".join(r.tags), r.notes, r.id)).lower()
        return all(word in haystack for word in self.filter_text.lower().split())

    def _visible_snaps(self) -> list[RunSnapshot]:
        return [s for s in self.snapshots if self._matches(s)]

    def _sorted_snaps(self, snaps: list[RunSnapshot]) -> list[RunSnapshot]:
        obj_name = self._objective_name()
        col = self._sort_col

        def key_of(s: RunSnapshot):
            r = s.info
            if col == "objective":
                return s.metrics.get(obj_name) if obj_name else None
            if col == "runtime":
                return r.runtime_seconds()
            if col == "status":
                return status_rank(r.state)
            if col == "started":
                return r.created_at or None
            if col == "name":
                return natural_key(r.name)
            if col == "group":
                return natural_key(r.group) if r.group else None
            if col == "tags":
                return natural_key(", ".join(r.tags)) if r.tags else None
            if col == "note":
                return natural_key(" ".join(r.notes.split())) if r.notes.strip() else None
            return natural_key(r.id)

        present = [(key_of(s), s) for s in snaps if key_of(s) is not None]
        empty = [s for s in snaps if key_of(s) is None]
        present.sort(key=lambda pair: pair[0], reverse=self._sort_desc)
        ordered = [s for _, s in present] + empty
        return pinned_first(ordered, self.pinned, lambda s: s.info.id)

    def _render_runs(self) -> None:
        table = self.query_one("#sweep-runs", DataTable)
        cursor_key = self._cursor_run_id()
        table.clear()
        obj_name = self._objective_name()
        for label, col_id in HEADER_TO_KEY.items():
            arrow = f" {'↓' if self._sort_desc else '↑'}" if col_id == self._sort_col else ""
            if label in [str(k.value) for k in table.columns]:
                col_key = next(k for k in table.columns if str(k.value) == label)
                hdr_label = plain(label + arrow)
                table.columns[col_key].label = hdr_label
                table.columns[col_key].content_width = max(table.columns[col_key].content_width, hdr_label.cell_len)
        table.refresh(layout=True)
        for snap in self._sorted_snaps(self._visible_snaps()):
            r = snap.info
            shown_name: Any = r.name if self.full_names else truncate_middle(r.name, MAX_RUN_NAME_CHARS)
            if r.id in self.pinned or r.id in self.selected:
                shown_name = Text.assemble(
                    *([("★ ", "bold yellow")] if r.id in self.pinned else []),
                    *([("✓ ", "bold green")] if r.id in self.selected else []),
                    shown_name,
                )
            status = Text("● " + r.state if r.state == "running" else (r.state or "—"), style=STATE_STYLES.get(r.state, ""))
            val = snap.metrics.get(obj_name) if obj_name else None
            obj_cell = Text("—", style="dim") if val is None else Text(
                f"{val:.6g}", justify="right", style="bold green" if r.id == self._best_id else ""
            )
            note = truncate_note(r.notes, MAX_NOTE_CHARS)
            table.add_row(
                plain(shown_name) if isinstance(shown_name, str) else shown_name,
                status,
                obj_cell,
                plain(fmt_time(r.created_at)),
                Text(fmt_duration(r.runtime_seconds()), justify="right"),
                plain(r.group or "—"),
                plain(", ".join(r.tags) or "—"),
                plain(note),
                plain(r.id),
                key=r.id,
            )
        if cursor_key and cursor_key in self._by_id:
            try:
                table.move_cursor(row=table.get_row_index(cursor_key), animate=False)
            except Exception:
                pass
        self._update_runs_status()

    def _update_runs_status(self) -> None:
        total = len(self.snapshots)
        shown = len(self._visible_snaps())
        parts = [f"{total} run{'s' * (total != 1)}"]
        if self.sweep_info and self.sweep_info.state:
            parts.append(f"sweep {self.sweep_info.state.lower()}")
        if self.sweep_info and self.sweep_info.metric_name:
            goal = "↑" if self.sweep_info.higher_is_better else "↓"
            parts.append(f"{self.sweep_info.metric_name} ({goal})")
        if self.filter_text:
            parts.append(f"filter “{self.filter_text}”: {shown} shown")
        running = sum(s.info.state == "running" for s in self.snapshots)
        if running:
            parts.append(f"{running} running")
        if self.selected:
            parts.append(f"{len(self.selected)} selected")
        self.query_one("#runs-status", Static).update(plain("  ·  ".join(parts)))

    def on_data_table_header_selected(self, event: DataTable.HeaderSelected) -> None:
        if event.data_table.id != "sweep-runs":
            return
        event.stop()
        col = HEADER_TO_KEY.get(str(event.column_key.value))
        if col is None:
            return
        if col == self._sort_col:
            self._sort_desc = not self._sort_desc
        else:
            self._sort_col = col
            if col == "objective":
                self._sort_desc = bool(self.sweep_info and self.sweep_info.higher_is_better)
            else:
                self._sort_desc = col in ("started", "runtime")
        self._render_runs()

    def _siblings(self) -> list[tuple[RunRef, str]]:
        return [
            (RunRef(self.entity, self.project, s.info.id, s.info.version), s.info.name)
            for s in self._sorted_snaps(self._visible_snaps())
        ]

    def _open_run_snap(self, snap: RunSnapshot) -> None:
        ref = RunRef(self.entity, self.project, snap.info.id, snap.info.version)
        groups, tags = self._known_groups_and_tags()
        self.app.push_screen(RunScreen(ref, snap.info.name, groups, tags, siblings=self._siblings()))

    def action_sort(self) -> None:
        has_obj = bool(self.sweep_info and self.sweep_info.metric_name)
        self.app.push_screen(SweepSortDialog(self._sort_col, self._sort_desc, has_obj), self._on_sort)

    def _on_sort(self, col: str | None) -> None:
        if col is None:
            return
        if col == self._sort_col:
            self._sort_desc = not self._sort_desc
        else:
            self._sort_col = col
            if col == "objective":
                self._sort_desc = bool(self.sweep_info and self.sweep_info.higher_is_better)
            else:
                self._sort_desc = col in ("started", "runtime")
        self._render_runs()

    def action_open_best_run(self) -> None:
        if self._best_id and self._best_id in self._by_id:
            self._open_run_snap(self._by_id[self._best_id])

    def on_data_table_row_selected(self, event: DataTable.RowSelected) -> None:
        if event.data_table.id != "sweep-runs":
            return
        event.stop()
        run_id = str(event.row_key.value)
        snap = self._by_id.get(run_id)
        if snap is not None:
            self._open_run_snap(snap)

    def _cursor_run_id(self) -> str | None:
        table = self.query_one("#sweep-runs", DataTable)
        if not table.row_count:
            return None
        return str(table.coordinate_to_cell_key(table.cursor_coordinate).row_key.value)

    def _targets(self) -> list[RunSnapshot]:
        keys = self.selected or ([k] if (k := self._cursor_run_id()) else [])
        return [self._by_id[k] for k in keys if k in self._by_id]

    def _prune_selection(self) -> None:
        kept = [k for k in self.selected if k in self._by_id]
        if kept != self.selected:
            self.selected = kept

    def _known_groups_and_tags(self) -> tuple[list[str], list[str]]:
        groups = sorted({s.info.group for s in self.snapshots if s.info.group})
        tags = sorted({t for s in self.snapshots for t in s.info.tags if t})
        return groups, tags

    # ---- overview tab -----------------------------------------------------------------
    def _render_overview(self, best: tuple[RunInfo, float] | None) -> None:
        info = self.sweep_info
        if info is None:
            return
        counts = Counter(s.info.state or "unknown" for s in self.snapshots)
        breakdown = ", ".join(f"{n} {st}" for st, n in sorted(counts.items()))
        state_upper = (info.state or "").upper()
        status_cell = (
            Text(
                ("● " if state_upper == "RUNNING" else "") + state_upper.lower(),
                style=SWEEP_STATE_STYLES.get(state_upper, ""),
            )
            if state_upper
            else Text("—", style="dim")
        )
        if info.expected_run_count and info.expected_run_count > 0:
            bar_w = 16
            frac = min(1.0, len(self.snapshots) / info.expected_run_count)
            filled = round(bar_w * frac)
            pct = round(frac * 100)
            runs_cell = Text()
            runs_cell.append(f"{len(self.snapshots)} / {info.expected_run_count}  ")
            runs_cell.append("━" * filled, style="bold green")
            runs_cell.append("─" * (bar_w - filled), style="dim")
            runs_cell.append(f" {pct}%")
            if breakdown:
                runs_cell.append(f"  ({breakdown})", style="dim")
        else:
            run_text = f"{len(self.snapshots)}" + (f" ({breakdown})" if breakdown else "")
            runs_cell = Text(run_text)
        if best:
            best_cell = Text.assemble(f"{best[0].name} ({best[0].id}) = ", (f"{best[1]:.6g}", "bold green"))
        else:
            best_cell = Text("—", style="dim")
        goal_arrow = "↑ maximize" if info.higher_is_better else "↓ minimize"
        grid = Table.grid(padding=(0, 2))
        grid.add_column()
        grid.add_column(overflow="fold")
        rows: list[tuple[str, Text | str]] = [
            ("Status", status_cell),
            ("Method", info.method or "—"),
            ("Objective", info.metric_name or "—"),
            ("Goal", goal_arrow),
            ("Best run", best_cell),
            ("Runs", runs_cell),
            ("Created", fmt_time(info.created_at)),
            ("Updated", fmt_time(info.updated_at)),
            ("ID", info.id),
        ]
        if info.description:
            rows.append(("Description", info.description))
        for label, value in rows:
            grid.add_row(Text(label, style="dim"), value if isinstance(value, Text) else Text(value))
        self.query_one("#sweep-facts", Static).update(grid)

        tree = self.query_one("#sweep-config", Tree)
        tree.clear()
        tree.root.expand()
        if info.config:
            populate_config_tree(tree.root, info.config)

    # ---- filter & back ----------------------------------------------------------------
    def action_filter(self) -> None:
        if self.active_tab != "runs":
            return
        box = self.query_one("#sweep-filter", Input)
        box.display = True
        box.focus()

    def on_input_changed(self, event: Input.Changed) -> None:
        if event.input.id == "sweep-filter":
            event.stop()
            self.filter_text = event.value.strip()
            self._render_runs()
            self.refresh_bindings()

    def on_input_submitted(self, event: Input.Submitted) -> None:
        if event.input.id == "sweep-filter":
            event.stop()
            self.query_one("#sweep-runs", DataTable).focus()

    def action_focus_results(self) -> None:
        if self.active_tab == "runs":
            self.query_one("#sweep-runs", DataTable).focus()

    def action_back(self) -> None:
        box = self.query_one("#sweep-filter", Input)
        if self.active_tab == "runs" and box.display:
            box.value = ""
            box.display = False
            self._render_runs()
            self.query_one("#sweep-runs", DataTable).focus()
        else:
            self.app.pop_screen()

    # ---- runs actions -----------------------------------------------------------------
    async def action_toggle_select(self) -> None:
        if self.active_tab != "runs":
            return
        key = self._cursor_run_id()
        if key is None or key not in self._by_id:
            return
        if key in self.selected:
            self.selected.remove(key)
        else:
            self.selected.append(key)
        self._render_runs()
        if self.ready:
            await self._sync_plots_pane()
        self.refresh_bindings()

    async def action_select_shown(self) -> None:
        if self.active_tab != "runs":
            return
        for s in self._visible_snaps():
            if s.info.id not in self.selected:
                self.selected.append(s.info.id)
        self._render_runs()
        if self.ready:
            await self._sync_plots_pane()
        self.refresh_bindings()

    async def action_clear_selection(self) -> None:
        self.selected = []
        self._render_runs()
        if self.ready:
            await self._sync_plots_pane()
        self.refresh_bindings()

    def action_toggle_full_names(self) -> None:
        self.full_names = not self.full_names
        self.app.preferences.set("runs_full_names", self.full_names)
        self._render_runs()
        self.refresh_bindings()

    def action_compare(self) -> None:
        chosen = [self._by_id[k] for k in self.selected if k in self._by_id]
        if len(chosen) < 2:
            return
        if len(chosen) > MAX_RUNS:
            self.notify(f"At most {MAX_RUNS} runs can be compared at once ({len(chosen)} are selected).", severity="warning")
            return
        runs = [(RunRef(self.entity, self.project, s.info.id, s.info.version), s.info.name) for s in chosen]
        self.app.push_screen(CompareScreen(self.entity, self.project, runs))

    def action_copy_id(self) -> None:
        if self.active_tab == "overview":
            self.app.copy_to_clipboard(self.sweep_id)
            self.notify(f"Copied sweep ID {self.sweep_id}")
        elif self.active_tab == "runs":
            key = self._cursor_run_id()
            if key:
                self.app.copy_to_clipboard(key)
                self.notify(f"Copied run ID {key}")

    async def action_pin(self) -> None:
        if self.active_tab == "plots":
            await self.plots_pane.action_pin_item()
            return
        targets = [s.info.id for s in self._targets()]
        if targets:
            self.pins.toggle("runs", *targets)
            self.pinned = self.pins.get("runs")
            self._render_runs()

    def action_actions(self) -> None:
        if self.active_tab == "plots":
            self.plots_pane.action_add_chart()
            return
        targets = self._targets()
        if targets:
            running = sum(1 for s in targets if s.info.state == "running")
            self.app.push_screen(RunActionsDialog(len(targets), running), self._on_run_action)

    def _on_run_action(self, action: str | None) -> None:
        targets = self._targets()
        client = self.app.client
        if not action or not targets:
            return
        names = "\n".join(f"  • {s.info.name} ({s.info.id})" for s in targets[:8])
        if len(targets) > 8:
            names += f"\n  … and {len(targets) - 8} more"
        if action == "stop":
            running = [s for s in targets if s.info.state == "running"]
            self.app.push_screen(
                ConfirmDialog(f"Stop {len(running)} run{'s' * (len(running) != 1)}?", names, yes="Yes, stop", no="No"),
                lambda yes: self._apply("Stop", client.stop_run, running) if yes else None,
            )
        elif action == "group":
            groups, _ = self._known_groups_and_tags()
            self.app.push_screen(
                GroupDialog(groups),
                lambda g: self._apply("Set group", lambda ref: client.set_group(ref, g), targets) if g else None,
            )
        elif action == "tags":
            _, tags = self._known_groups_and_tags()
            self.app.push_screen(
                TagsDialog(tags, []),
                lambda t: self._apply("Add tags", lambda ref: client.add_tags(ref, t), targets) if t else None,
            )
        elif action == "note":
            current = "" if len(targets) != 1 else targets[0].info.notes
            allow_delete = any(bool(s.info.notes) for s in targets)
            self.app.push_screen(
                NoteDialog(current, allow_delete=allow_delete),
                lambda n: None if n is None else self._apply("Set note" if n else "Delete note", lambda ref: client.set_notes(ref, n), targets),
            )
        elif action == "delete":
            self.app.push_screen(
                DeleteRunsDialog(
                    f"Delete {len(targets)} run{'s' * (len(targets) != 1)} for good?",
                    names + "\n\nTheir metrics, logs, config and files are deleted from W&B and cannot\n"
                    "be brought back. Artifacts they logged are kept unless you tick the box below.",
                    ok=f"Delete {len(targets)}",
                ),
                lambda choice: self._apply(
                    "Delete" + (" (+ artifacts)" if choice.artifacts else ""),
                    lambda ref: client.delete_run(ref, choice.artifacts),
                    targets,
                ) if choice else None,
            )

    @work(thread=True, group="bulk")
    def _apply(self, label: str, write, snaps: list[RunSnapshot]) -> None:
        def one(snap: RunSnapshot) -> tuple[str, str | None]:
            ref = RunRef(self.entity, self.project, snap.info.id, snap.info.version)
            try:
                write(ref)
                return snap.info.id, None
            except Exception as exc:
                return snap.info.id, f"{snap.info.name}: {exc}"

        done, failures = [], []
        with ThreadPoolExecutor(max_workers=min(len(snaps), BULK_WORKERS)) as pool:
            for key, err in pool.map(one, snaps):
                if err is None:
                    done.append(key)
                else:
                    failures.append(err)
        self.app.call_from_thread(self._applied, label, len(snaps), done, failures)

    def _applied(self, label: str, total: int, done: list[str], failures: list[str]) -> None:
        if label.startswith("Delete"):
            self.app.deleted_runs.update((self.entity, self.project, k) for k in done)
        self.app.touched_projects.add((self.entity, self.project))
        if failures:
            self.notify(f"{label}: {len(done)} of {total} done. Failed — {failures[0]}", severity="error")
        else:
            self.notify(f"{label}: done for {len(done)} run{'s' * (len(done) != 1)}.")
        self.load()

    # ---- sweep state controls & link --------------------------------------------------
    def _confirm_sweep_state(self, target: str, heading: str, body: str, yes: str) -> None:
        self.app.push_screen(
            ConfirmDialog(heading, f"“{self.sweep_name}” ({self.sweep_id})\n\n{body}", yes=yes, no="No"),
            lambda ok: self._write_sweep_state(target) if ok else None,
        )

    def action_pause_sweep(self) -> None:
        if self.sweep_info and self.sweep_info.state == "RUNNING":
            self._confirm_sweep_state("PAUSED", "Pause this sweep?", "Agents stop launching new runs until resumed.", "Yes, pause")

    def action_resume_sweep(self) -> None:
        if self.sweep_info and self.sweep_info.state == "PAUSED":
            self._confirm_sweep_state("RUNNING", "Resume this sweep?", "Agents will start launching new runs again.", "Yes, resume")

    def action_cancel_sweep(self) -> None:
        if self.sweep_info and self.sweep_info.state in ("RUNNING", "PAUSED", "PENDING"):
            self._confirm_sweep_state("CANCELED", "Cancel this sweep?", "Canceling stops the sweep and cannot be undone.", "Yes, cancel")

    @work(thread=True, group="write")
    def _write_sweep_state(self, target: str) -> None:
        try:
            new_state = self.app.client.set_sweep_state(self.entity, self.project, self.sweep_id, target)
        except Exception as exc:
            self.app.call_from_thread(self.notify, f"Could not update sweep state: {exc}", severity="error")
            return
        self.app.call_from_thread(self._sweep_state_saved, new_state)

    def _sweep_state_saved(self, new_state: str) -> None:
        self.app.touched_projects.add((self.entity, self.project))
        self.notify(f"Sweep {self.sweep_id} is now {new_state.lower()}.")
        self.load()

    def action_sweep_o(self) -> None:
        if self.active_tab == "plots":
            self.plots_pane.action_chart_options()
        else:
            self._open_sweep_link()

    @work(thread=True, group="link", exclusive=True)
    def _open_sweep_link(self) -> None:
        try:
            url = self.app.client.sweep_url(self.entity, self.project, self.sweep_id)
        except Exception as exc:
            self.app.call_from_thread(self.notify, f"Could not get the link: {exc}", severity="error")
            return
        self.app.call_from_thread(self.app.open_link, url)

    # ---- plots tab forwarding ---------------------------------------------------------
    def action_new_panel(self) -> None:
        if self.active_tab == "plots":
            self.plots_pane.action_new_panel()

    def action_delete_item(self) -> None:
        if self.active_tab == "plots":
            self.plots_pane.action_delete_item()

    def action_reset_layout(self) -> None:
        if self.active_tab == "plots":
            self.plots_pane.action_reset_layout()

    def action_focus_chart(self, delta: int) -> None:
        if self.active_tab == "plots":
            self.plots_pane.action_focus_chart(delta)

    def action_focus_panels(self) -> None:
        if self.active_tab == "plots":
            self.plots_pane.action_focus_panels()

    def action_cycle_focus(self, delta: int) -> None:
        if self.active_tab == "plots":
            self.plots_pane.action_cycle_focus(delta)

    def on_screen_resume(self) -> None:
        key = (self.entity, self.project)
        if key in self.app.touched_projects:
            self.app.touched_projects.discard(key)
            self.load()
