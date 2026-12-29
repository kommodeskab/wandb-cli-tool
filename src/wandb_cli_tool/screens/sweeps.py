"""List of W&B sweeps in a project with live watching, pins, filter, and state controls."""

from __future__ import annotations

from typing import TYPE_CHECKING, Iterator

from rich.console import RenderableType
from rich.text import Text
from textual import work
from textual.app import ComposeResult
from textual.binding import Binding
from textual.widgets import DataTable, Input

from ..formatting import fmt_count, fmt_time
from ..layout_store import project_key
from ..pins import Pins, pinned_first
from .browse import BrowseScreen, Item, items_from_cache
from .dialogs import ConfirmDialog
from .filterinput import FilterInput
from .sweep import SweepScreen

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


def sweep_runs_text(run_count: int | None, expected: int | None) -> str:
    if run_count is None:
        return "—"
    if expected is not None:
        return f"{run_count}/{expected}"
    return str(run_count)


class SweepsScreen(BrowseScreen):
    BINDINGS = [
        Binding("escape", "back", "Back"),
        Binding("slash", "filter", "Filter"),
        Binding("r", "reload", "Refresh"),
        Binding("p", "pin", "Pin"),
        Binding("P", "pause_sweep", "Pause sweep"),
        Binding("R", "resume_sweep", "Resume sweep"),
        Binding("C", "cancel_sweep", "Cancel sweep"),
        Binding("o", "open_in_browser", "Open in browser"),
        Binding("y", "copy_id", "Copy ID"),
    ]
    DEFAULT_CSS = "#filter { display: none; margin: 0 1; }"
    columns = ("Sweep", "Status", "Method", "Metric", "Goal", "Runs", "Created", "ID")
    empty_text = "No sweeps in this project."
    app: "WandbCliApp"

    def __init__(self, entity: str, project: str, highlight: str = "") -> None:
        super().__init__()
        self.entity = entity
        self.project = project
        self.title_text = f"Sweeps — {entity}/{project}"
        self._highlight = highlight
        self.filter_text = ""
        self.pinned: list[str] = []
        self._watching = False

    def compose_before_table(self) -> ComposeResult:
        yield FilterInput(placeholder="Filter: name, status, method, metric or id", id="filter")

    def prepare(self) -> None:
        self.pins = Pins(self.app.preferences, project_key(self.entity, self.project))
        self.pinned = self.pins.get("sweeps")
        self.set_interval(WATCH_SECONDS, self._watch_tick)

    def display_order(self, items: list[Item]) -> list[Item]:
        return pinned_first(items, self.pinned, lambda i: i.key)

    def has_custom_order(self) -> bool:
        return bool(self.pinned) or bool(self.filter_text)

    def status_suffix(self) -> str:
        filtered = (
            f"  ·  filter “{self.filter_text}”: {sum(self._matches(i) for i in self._items.values())} shown"
            if self.filter_text else ""
        )
        running = sum(i.cells[1].upper() == "RUNNING" for i in self._items.values())
        watching = f"  ·  watching {running} running" if running else ""
        return filtered + watching

    def _matches(self, item: Item) -> bool:
        text = "\n".join(item.cells).lower()
        return all(word in text for word in self.filter_text.lower().split())

    def _add_row(self, item: Item) -> None:
        if self._matches(item):
            super()._add_row(item)

    def _cursor_state(self) -> str:
        key = self._cursor_key()
        item = self._items.get(key) if key else None
        return item.cells[1].upper() if item else ""

    def check_action(self, action: str, parameters: tuple) -> bool | None:
        state = self._cursor_state()
        if action == "pause_sweep":
            return state == "RUNNING"
        if action == "resume_sweep":
            return state == "PAUSED"
        if action == "cancel_sweep":
            return state in ("RUNNING", "PAUSED", "PENDING")
        if action in ("open_in_browser", "copy_id", "pin"):
            return self._cursor_key() is not None
        return True

    def on_data_table_row_highlighted(self, event: DataTable.RowHighlighted) -> None:
        self.refresh_bindings()

    def action_filter(self) -> None:
        box = self.query_one("#filter", Input)
        box.display = True
        box.focus()

    def on_input_changed(self, event: Input.Changed) -> None:
        if event.input.id == "filter":
            event.stop()
            self.filter_text = event.value.strip()
            self.resort()
            self._status_done()

    def on_input_submitted(self, event: Input.Submitted) -> None:
        if event.input.id == "filter":
            event.stop()
            self.query_one("#items", DataTable).focus()

    def action_focus_results(self) -> None:
        self.query_one("#items", DataTable).focus()

    def action_back(self) -> None:
        box = self.query_one("#filter", Input)
        if box.display:
            box.value = ""
            box.display = False
            self.query_one("#items", DataTable).focus()
        else:
            self.app.pop_screen()

    def action_pin(self) -> None:
        key = self._cursor_key()
        if key is None or key not in self._items:
            return
        table = self.query_one("#items", DataTable)
        row = table.cursor_row
        self.pins.toggle("sweeps", key)
        self.pinned = self.pins.get("sweeps")
        self.resort()
        if table.row_count:
            table.move_cursor(row=min(row, table.row_count - 1), animate=False)

    def action_copy_id(self) -> None:
        key = self._cursor_key()
        if key in self._items:
            self.app.copy_to_clipboard(key)
            self.notify(f"Copied sweep ID {key}")

    def action_open_in_browser(self) -> None:
        key = self._cursor_key()
        if key in self._items:
            self._open_link(key)

    @work(thread=True, group="link", exclusive=True)
    def _open_link(self, sweep_id: str) -> None:
        try:
            url = self.app.client.sweep_url(self.entity, self.project, sweep_id)
        except Exception as exc:
            self.app.call_from_thread(self.notify, f"Could not get the link: {exc}", severity="error")
            return
        self.app.call_from_thread(self.app.open_link, url)

    def _confirm_state(self, target: str, heading: str, body: str, yes: str) -> None:
        key = self._cursor_key()
        item = self._items.get(key) if key else None
        if item is None:
            return
        self.app.push_screen(
            ConfirmDialog(heading, f"“{item.label}” ({item.key})\n\n{body}", yes=yes, no="No"),
            lambda ok: self._write_state(item.key, target) if ok else None,
        )

    def action_pause_sweep(self) -> None:
        if self._cursor_state() == "RUNNING":
            self._confirm_state("PAUSED", "Pause this sweep?", "Agents stop launching new runs until resumed.", "Yes, pause")

    def action_resume_sweep(self) -> None:
        if self._cursor_state() == "PAUSED":
            self._confirm_state("RUNNING", "Resume this sweep?", "Agents will start launching new runs again.", "Yes, resume")

    def action_cancel_sweep(self) -> None:
        if self._cursor_state() in ("RUNNING", "PAUSED", "PENDING"):
            self._confirm_state("CANCELED", "Cancel this sweep?", "Canceling stops the sweep and cannot be undone.", "Yes, cancel")

    @work(thread=True, group="write")
    def _write_state(self, sweep_id: str, target: str) -> None:
        try:
            new_state = self.app.client.set_sweep_state(self.entity, self.project, sweep_id, target)
        except Exception as exc:
            self.app.call_from_thread(self.notify, f"Could not update sweep state: {exc}", severity="error")
            return
        self.app.call_from_thread(self._state_updated, sweep_id, new_state)

    def _state_updated(self, sweep_id: str, new_state: str) -> None:
        self.notify(f"Sweep {sweep_id} is now {new_state.lower()}.")
        self.refresh_in_place()

    def _watch_tick(self) -> None:
        if self.app.screen is not self or self._watching:
            return
        if any(i.cells[1].upper() == "RUNNING" for i in self._items.values()):
            self._watching = True
            self.refresh_in_place()

    def _replace(self, items) -> None:
        self._watching = False
        super()._replace(items)
        self._apply_highlight()
        self.refresh_bindings()

    def _finish(self) -> None:
        super()._finish()
        self._apply_highlight()
        self.refresh_bindings()

    def _apply_highlight(self) -> None:
        if self._highlight and self._highlight in self._items:
            self._restore_cursor(self._highlight)
            self._highlight = ""

    def _fail(self, message: str) -> None:
        if self._watching:
            self._watching = False
            self._status_done()
            return
        super()._fail(message)

    def fetch(self) -> Iterator[Item]:
        for s in self.app.client.iter_sweeps(self.entity, self.project):
            state = (s.state or "").upper()
            cells = (
                s.name,
                state or "—",
                s.method or "—",
                s.metric_name or "—",
                s.metric_goal or "—",
                sweep_runs_text(s.run_count, s.expected_run_count),
                fmt_time(s.created_at),
                s.id,
            )
            yield Item(s.id, cells, state)

    def render_cells(self, item: Item) -> tuple[RenderableType, ...]:
        name, state, method, metric, goal, runs, created, sweep_id = item.cells
        shown_name: RenderableType = Text.assemble(("★ ", "bold yellow"), name) if item.key in self.pinned else name
        status = Text("● " + state.lower() if state == "RUNNING" else state.lower(), style=SWEEP_STATE_STYLES.get(state, ""))
        return (shown_name, status, method, metric, goal, Text(runs, justify="right"), created, sweep_id)

    @property
    def _cache_key(self) -> str:
        return f"sweeps:{self.entity}/{self.project}"

    def cached_items(self) -> list[Item] | None:
        return items_from_cache(self.app.cache.get("list", self._cache_key), len(self.columns))

    def store_items(self, items: list[Item]) -> None:
        self.app.cache.set("list", self._cache_key, [i.to_json() for i in items])

    def open_item(self, item: Item) -> None:
        self.app.push_screen(SweepScreen(self.entity, self.project, item.key, item.label))

    def on_screen_resume(self) -> None:
        key = (self.entity, self.project)
        if key in self.app.touched_projects:
            self.app.touched_projects.discard(key)
            self.refresh_in_place()

    def action_reload(self) -> None:
        self.reload()
