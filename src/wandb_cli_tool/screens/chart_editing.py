"""Adding, changing and deleting the charts of the project's layout, for every screen that shows it
(one run, or a comparison of runs). The layout belongs to the project, so an edit made on either
screen is seen on the other.

A screen using this provides: `ready`, `chart_layout`, `selected`, `panels`, `metrics`,
`system_metrics`, `tables`, `images`, `audios`, `_layout_key`, `empty_note`, `_focused_chart()`,
`_refresh_panel_list()`, `_show_panel(focus)`, `_update_status()` and `action_focus_panels()`.
`focus` and the chart indexes used here are positions in the LAYOUT's panel (not in what is drawn:
a comparison draws a multi-metric plot as several charts)."""

from __future__ import annotations

from ..charts import AUDIO, BAR, IMAGE, PARALLEL, PCA, PLOT, SCATTER, TABLE, ChartSpec
from .chart_dialogs import (
    AudioDialog, BarDialog, ChartKindDialog, ChartOptionsDialog, ImageDialog, PlotDialog, TableDialog,
)
from .cross_dialogs import PCADialog, ParallelCoordsDialog, ScatterDialog
from .dialogs import ConfirmDialog, NewPanelDialog

EDIT_ACTIONS = ("new_panel", "add_chart", "chart_options", "pin_item", "delete_item", "reset_layout")


class ChartEditing:
    empty_note = "This run has no metrics, tables, images or audio to chart."
    audios: tuple = ()  # a comparison does not show audio
    allow_cross_run: bool = False
    cross_run_only: bool = False
    param_fields: tuple = ()
    metric_fields: tuple = ()
    higher_metrics: set = set()
    default_log_fields: set = set()

    def _panel_list_focused(self) -> bool:
        try:
            return self.query_one("#panels").has_focus
        except Exception:
            return False

    def check_chart_action(self, action: str) -> bool | None:
        """Whether an editing action does something right now (the key bar lists only those)."""
        if action == "add_chart":
            return bool(self.ready and self.panels)
        if action == "chart_options":
            return self._focused_chart() is not None
        if action in ("delete_item", "pin_item"):
            return self._focused_chart() is not None or (
                bool(self.ready and self.panels) and self._panel_list_focused()
            )
        if action == "reset_layout":
            return bool(self.chart_layout and self.chart_layout.is_customized)
        return True

    def chart_key_label(self, action: str) -> str | None:
        if action == "pin_item":
            focused = self._focused_chart()
            if focused is not None and self.chart_layout:
                noun = {TABLE: "table", IMAGE: "images", AUDIO: "audio"}.get(focused[0].kind, "chart")
                verb = "Unpin" if self.chart_layout.is_chart_pinned(self.selected, focused[1]) else "Pin"
                return f"{verb} {noun}"
            if self.ready and self.panels and self.chart_layout and self._panel_list_focused():
                return "Unpin panel" if self.chart_layout.is_panel_pinned(self.selected) else "Pin panel"
            return "Pin"
        if action != "delete_item":
            return None
        focused = self._focused_chart()
        if focused is not None:
            return {TABLE: "Delete table", IMAGE: "Delete images", AUDIO: "Delete audio"}.get(focused[0].kind, "Delete chart")
        if self.ready and self.panels and self._panel_list_focused():
            return "Delete panel"
        return "Delete chart"

    def _save_layout(self) -> None:
        """Persist the customizations right away, so nothing is lost if the app is killed."""
        if not self.app.layout_store.save(self._layout_key, self.chart_layout.custom):
            self.notify("Could not save the chart layout (it still works for this session).", severity="warning")
        self._update_status()

    def action_new_panel(self) -> None:
        if self.ready:
            self.app.push_screen(NewPanelDialog(), self._on_new_panel)

    async def _on_new_panel(self, name: str | None) -> None:
        if not name:
            return
        self.selected = self.chart_layout.add_panel(name)
        self._save_layout()
        self._refresh_panel_list()
        await self._show_panel()

    def action_add_chart(self) -> None:
        """Step 1: what kind of chart? Step 2 (below) asks for that kind's details."""
        if not self.ready or not self.panels:
            return
        values = len(self.metrics) + len(self.system_metrics)
        n_params = len(self.param_fields)
        n_metrics = len(self.metric_fields)
        n_cross = n_params + n_metrics
        parallel_ok = n_cross >= 2
        scatter_ok = n_cross >= 2
        pca_ok = n_params >= 2 and n_metrics >= 1
        if self.cross_run_only:
            if not (parallel_ok or scatter_ok or pca_ok):
                self.notify(self.empty_note, severity="warning")
                return
        elif not (values or self.tables or self.images or self.audios or (self.allow_cross_run and (parallel_ok or scatter_ok or pca_ok))):
            self.notify(self.empty_note, severity="warning")
            return
        self.app.push_screen(
            ChartKindDialog(
                plot_ok=values >= 1,
                bar_ok=values >= 2,
                table_ok=bool(self.tables),
                image_ok=bool(self.images),
                audio_ok=bool(self.audios),
                include_cross_run=self.allow_cross_run,
                cross_run_only=self.cross_run_only,
                parallel_ok=parallel_ok,
                scatter_ok=scatter_ok,
                pca_ok=pca_ok,
            ),
            self._on_kind,
        )

    def _on_kind(self, kind: str | None) -> None:
        if kind == PLOT:
            self.app.push_screen(PlotDialog(self.metrics, self.system_metrics), self._on_add_chart)
        elif kind == BAR:
            self.app.push_screen(BarDialog(self.metrics, self.system_metrics), self._on_add_chart)
        elif kind == TABLE:
            self.app.push_screen(TableDialog(self.tables), self._on_add_chart)
        elif kind == IMAGE:
            self.app.push_screen(ImageDialog(self.images), self._on_add_chart)
        elif kind == AUDIO:
            self.app.push_screen(AudioDialog(self.audios), self._on_add_chart)
        elif kind == PARALLEL:
            self.app.push_screen(
                ParallelCoordsDialog(self.param_fields, self.metric_fields, default_higher=self.higher_metrics, default_logs=self.default_log_fields),
                self._on_add_chart,
            )
        elif kind == SCATTER:
            self.app.push_screen(
                ScatterDialog(self.param_fields, self.metric_fields, default_higher=self.higher_metrics),
                self._on_add_chart,
            )
        elif kind == PCA:
            self.app.push_screen(
                PCADialog(self.param_fields, self.metric_fields, default_higher=self.higher_metrics),
                self._on_add_chart,
            )

    async def _on_add_chart(self, spec: ChartSpec | None) -> None:
        if not spec:
            return
        index = self.chart_layout.add_chart(self.selected, spec)
        self._save_layout()
        self._refresh_panel_list()
        await self._show_panel(focus=index)

    def action_chart_options(self) -> None:
        focused = self._focused_chart()
        if focused is None:
            return
        spec, index = focused
        if spec.kind == PARALLEL:
            dialog = ParallelCoordsDialog(self.param_fields, self.metric_fields, initial=spec, default_higher=self.higher_metrics, default_logs=self.default_log_fields)
        elif spec.kind == SCATTER:
            dialog = ScatterDialog(self.param_fields, self.metric_fields, initial=spec, default_higher=self.higher_metrics)
        elif spec.kind == PCA:
            dialog = PCADialog(self.param_fields, self.metric_fields, initial=spec, default_higher=self.higher_metrics)
        else:
            dialog = ChartOptionsDialog(spec, self.metrics, self.system_metrics, self.tables, self.images, self.audios)
        self.app.push_screen(dialog, lambda new: self._on_edit_chart(index, new))

    async def _on_edit_chart(self, index: int, spec: ChartSpec | None) -> None:
        if not spec:
            return
        self.chart_layout.set_chart(self.selected, index, spec)
        self._save_layout()
        self._refresh_panel_list()
        await self._show_panel(focus=index)

    async def action_pin_item(self) -> None:
        """Pin the focused chart to the top of its panel, or the selected panel to the top of the list."""
        if not self.ready or not self.chart_layout:
            return
        focused = self._focused_chart()
        if focused is not None:
            _, index = focused
            new_index = self.chart_layout.toggle_pin_chart(self.selected, index)
            self._save_layout()
            self._refresh_panel_list()
            await self._show_panel(focus=new_index)
            self._update_status()
            return
        if self.panels and self._panel_list_focused():
            new_panel = self.chart_layout.toggle_pin_panel(self.selected)
            self.selected = new_panel
            self._shown_panel = new_panel
            self._save_layout()
            self._refresh_panel_list()

    def action_delete_item(self) -> None:
        """Delete the focused chart/table/image, or the selected panel when the panel list has focus."""
        if not self.ready:
            return
        focused = self._focused_chart()
        if focused is not None:
            spec, index = focused
            heading = {TABLE: "Delete this table?", IMAGE: "Delete these images?", AUDIO: "Delete this audio?"}.get(spec.kind, "Delete this chart?")
            self.app.push_screen(
                ConfirmDialog(heading, f"“{spec.title}”", yes="Yes, delete", no="No"),
                lambda yes: self._on_delete_chart(index, yes),
            )
            return
        if self.panels and self._panel_list_focused():
            panel_index = self.selected
            panel = self.panels[panel_index]
            n = len(panel.charts)
            suffix = f" ({n} item{'s' * (n != 1)})" if n else ""
            self.app.push_screen(
                ConfirmDialog("Delete this panel?", f"“{panel.name}”{suffix}", yes="Yes, delete", no="No"),
                lambda yes: self._on_delete_panel(panel_index, yes),
            )

    async def _on_delete_chart(self, index: int, yes: bool | None) -> None:
        if not yes:
            return
        self.chart_layout.remove_chart(self.selected, index)
        self._save_layout()
        self._refresh_panel_list()
        remaining = len(self.panels[self.selected].charts)
        await self._show_panel(focus=min(index, remaining - 1) if remaining else None)
        if not remaining:
            self.action_focus_panels()  # nothing left to focus in this panel

    async def _on_delete_panel(self, panel_index: int, yes: bool | None) -> None:
        if not yes:
            return
        self.chart_layout.remove_panel(panel_index)
        self.selected = min(panel_index, len(self.panels) - 1) if self.panels else 0
        self._save_layout()
        self._refresh_panel_list()
        await self._show_panel()
        self.action_focus_panels()

    def action_reset_layout(self) -> None:
        """Forget all panels, charts and edits made in this project (after confirming)."""
        if not self.ready:
            return
        if not self.chart_layout.is_customized:
            self.notify("This project already uses the default layout.")
            return
        self.app.push_screen(
            ConfirmDialog(
                "Back to the default layout?",
                "This removes the panels and charts you added, brings back the charts\n"
                "you deleted (and any deleted panels), and undoes chart edits.",
                yes="Yes, reset", no="No",
            ),
            self._on_reset,
        )

    async def _on_reset(self, yes: bool | None) -> None:
        if not yes:
            return
        self.chart_layout.reset()
        self.app.layout_store.reset(self._layout_key)
        self.selected = 0
        self._update_status()
        self._refresh_panel_list()
        await self._show_panel()
        self.notify("Charts reset to the default layout.")
