"""Headless Pilot tests for SweepsScreen, SweepScreen, CompareScreen cross-run plots,
and markup-safety with hostile bracketed names."""

from __future__ import annotations

import asyncio

import pytest
from textual.containers import Vertical
from textual.screen import Screen
from textual.widgets import DataTable, OptionList, Static, Tree

from conftest import FakeClient, FakePlayer
from test_run_detail_screens import screen_text
from wandb_cli_tool import config
from wandb_cli_tool.api import RunInfo, RunSnapshot, SweepInfo, SweepParam
from wandb_cli_tool.app import WandbCliApp
from wandb_cli_tool.charts import PARALLEL, PCA, SCATTER, ChartSpec
from wandb_cli_tool.config import Credentials
from wandb_cli_tool.layout_store import LayoutStore, project_key
from wandb_cli_tool.screens.chart_dialogs import ChartKindDialog
from wandb_cli_tool.screens.chart_viewer import ChartViewerScreen
from wandb_cli_tool.screens.compare import CompareScreen
from wandb_cli_tool.screens.cross_plots import CrossRunPlotsPane
from wandb_cli_tool.screens.cross_widgets import CrossRunUnavailableView, PCAPlotView, ParallelCoordsView, ScatterPlotView
from wandb_cli_tool.screens.dialogs import ConfirmDialog
from wandb_cli_tool.screens.runs import RunsScreen
from wandb_cli_tool.screens.sweep import SweepScreen
from wandb_cli_tool.screens.sweeps import SweepsScreen


async def settle(pilot, n=5):
    for _ in range(n):
        await pilot.pause()


class SweepFakeClient(FakeClient):
    RUNS = {
        ("me", "alpha"): [
            RunInfo(f"r{i}", f"run-{i}", "running" if i == 1 else "finished",
                    f"2024-05-01T12:0{i}:00", f"2024-05-01T10:0{i}:00",
                    "grp", ("t1",), "", "sw1" if i <= 4 else "")
            for i in range(1, 11)  # 10 runs (> MAX_RUNS=8)
        ]
    }
    SWEEPS = {
        ("me", "alpha"): [
            SweepInfo(
                id="sw1",
                name="bayes_opt",
                state="RUNNING",
                method="bayes",
                metric_name="score",
                metric_goal="maximize",
                parameters=(
                    SweepParam("lr", "log_uniform_values", 1e-4, 1e-1),
                    SweepParam("dropout", "uniform", 0.0, 0.5),
                    SweepParam("opt", "categorical", values=("adam", "sgd")),
                ),
                run_count=4,
                expected_run_count=10,
                created_at="2024-05-01T09:00:00Z",
                updated_at="2024-05-01T12:00:00Z",
                storage_id="st-sw1",
                config={"method": "bayes", "metric": {"name": "score", "goal": "maximize"}},
            ),
            SweepInfo(
                id="sw2",
                name="paused_grid",
                state="PAUSED",
                method="grid",
                metric_name="loss",
                metric_goal="minimize",
                parameters=(SweepParam("lr", values=(0.01, 0.1)),),
                run_count=2,
                created_at="2024-04-01T09:00:00Z",
                updated_at="2024-04-01T10:00:00Z",
                storage_id="st-sw2",
                config={"method": "grid"},
            ),
        ]
    }
    RUN_CONFIGS = {
        f"r{i}": {"lr": 10 ** (-4 + 0.3 * i), "dropout": 0.04 * i, "opt": "adam" if i % 2 == 0 else "sgd"}
        for i in range(1, 11)
    }
    RUN_VALUES = {
        f"r{i}": {"score": float(i) * 0.1, "loss": float(11 - i) * 0.2}
        for i in range(1, 11)
    }


def make_sweep_app(client_cls=SweepFakeClient):
    config.save(Credentials("k", "me"))
    return WandbCliApp(client_factory=client_cls, audio_player=FakePlayer())


async def test_runs_screen_sweep_column_has_no_v_plots_and_opens_sweep_plots():
    app = make_sweep_app()
    async with app.run_test(size=(150, 45)) as pilot:
        await settle(pilot, 5)
        await pilot.press("enter")  # alpha
        await settle(pilot, 6)
        runs_screen = app.screen
        assert isinstance(runs_screen, RunsScreen)
        table = runs_screen.query_one("#items", DataTable)
        assert [str(c.label) for c in table.columns.values()][-1] == "Sweep"

        # RunsScreen has no `v` / `cross_plots` shortcut.
        assert not hasattr(runs_screen, "action_cross_plots")
        assert all(b.action != "cross_plots" and b.key != "v" for b in runs_screen.BINDINGS)

        # Open Sweeps list (`x`) — highlights the cursor run's sweep (`sw1`).
        await pilot.press("x")
        await settle(pilot, 6)
        assert isinstance(app.screen, SweepsScreen)
        assert app.screen._cursor_key() == "sw1"

        # Open the sweep and press `2` for Plots.
        await pilot.press("enter")
        await settle(pilot, 8)
        assert isinstance(app.screen, SweepScreen)
        await pilot.press("2")
        await settle(pilot, 8)
        assert len(list(app.screen.query(ParallelCoordsView))) == 1
        assert len(list(app.screen.query(PCAPlotView))) == 1
        assert len(list(app.screen.query(ScatterPlotView))) == 1


async def test_sweeps_screen_pin_copy_link_and_state_controls():
    app = make_sweep_app()
    async with app.run_test(size=(150, 45)) as pilot:
        await settle(pilot, 5)
        await pilot.press("enter")
        await settle(pilot, 6)
        await pilot.press("x")
        await settle(pilot, 6)
        screen = app.screen
        assert isinstance(screen, SweepsScreen)
        copied = []
        app.copy_to_clipboard = copied.append
        await pilot.press("y")
        assert copied == ["sw1"]

        # Running sweep shows Pause & Cancel, hides Resume.
        assert screen.check_action("pause_sweep", ()) is True
        assert screen.check_action("resume_sweep", ()) is False
        assert screen.check_action("cancel_sweep", ()) is True

        # Pause with confirmation.
        await pilot.press("P")
        await settle(pilot)
        assert isinstance(app.screen, ConfirmDialog)
        await pilot.press("y")
        await settle(pilot, 6)
        assert ("sweep_state", "sw1", "PAUSED") in app.client.writes
        assert screen.check_action("pause_sweep", ()) is False
        assert screen.check_action("resume_sweep", ()) is True


async def test_sweep_screen_tabs_plots_fullscreen_and_overview_controls():
    app = make_sweep_app()
    async with app.run_test(size=(150, 50)) as pilot:
        await settle(pilot, 5)
        await pilot.press("enter")
        await settle(pilot, 6)
        await pilot.press("x")
        await settle(pilot, 6)
        await pilot.press("enter")  # open sw1
        await settle(pilot, 8)
        screen = app.screen
        assert isinstance(screen, SweepScreen)
        table = screen.query_one("#sweep-runs", DataTable)
        assert table.row_count == 4  # r1..r4 belong to sw1
        # Default sort on maximize sweep is Objective descending -> best run r4 first.
        first_obj = str(table.get_row_at(0)[2])
        assert first_obj == "0.4"

        # SweepScreen has NO `v` / `cross_plots` binding: `2: Plots` is the single entry point.
        assert not hasattr(screen, "action_cross_plots")
        assert all(b.action != "cross_plots" for b in screen.BINDINGS)

        # Plots tab (`2`): 3 default plots in Sweep (Parallel, PCA, Objective vs Index Pareto)
        # + per-parameter OLS Scatter panel.
        await pilot.press("2")
        await settle(pilot, 8)
        panels = screen.query_one("#panels", OptionList)
        panel_names = [str(panels.get_option_at_index(i).prompt) for i in range(panels.option_count)]
        assert panel_names == ["Sweep (3)", "Scatter (3)"]
        pc = screen.query_one(ParallelCoordsView)
        assert pc.data is not None and pc.data.shown_runs == 4
        assert len(list(screen.query(PCAPlotView))) == 1
        assert len(list(screen.query(ScatterPlotView))) == 1
        idx_sc = screen.query_one(ScatterPlotView)
        assert idx_sc.spec.x == "run:index" and idx_sc.spec.pareto == "max"

        # Toggle high-res mode (`h`) on ParallelCoordsView: persists and opens ImageViewerScreen on Enter.
        from wandb_cli_tool.screens.image_viewer import ImageViewerScreen

        pc.focus()
        await settle(pilot, 2)
        assert pc.toggle_state("toggle_hires") is False
        await pilot.press("h")
        await settle(pilot, 10)
        assert pc.toggle_state("toggle_hires") is True
        saved = LayoutStore().load(f"sweep:me/alpha/sw1")
        assert saved.edited["Sweep"]["parallel:metric:score"].hires is True
        await pilot.press("enter")
        await settle(pilot, 6)
        assert isinstance(app.screen, ImageViewerScreen)
        await pilot.press("escape")
        await settle(pilot, 4)

        # Toggle back to Braille (`h`) and verify Enter opens ChartViewerScreen.
        pc.focus()
        await settle(pilot, 2)
        await pilot.press("h")
        await settle(pilot, 5)
        assert pc.toggle_state("toggle_hires") is False
        await pilot.press("enter")
        await settle(pilot, 5)
        assert isinstance(app.screen, ChartViewerScreen)
        await pilot.press("escape")
        await settle(pilot, 4)

        # Check Scatter panel contains OLS scatter plots colored by objective.
        panels.highlighted = 1
        await settle(pilot, 6)
        scatters = list(screen.query(ScatterPlotView))
        assert len(scatters) == 3
        assert all(s.spec.regression is True and s.spec.color_mode == "metric" for s in scatters)

        # Open ScatterDialog and verify X-axis picker offers both index and walltime.
        from wandb_cli_tool.screens.cross_dialogs import ScatterDialog

        await pilot.press("a")
        await settle(pilot, 2)
        await pilot.press("down", "enter")
        await settle(pilot, 4)
        assert isinstance(app.screen, ScatterDialog)
        x_labels = [str(lbl) for lbl, _ in app.screen.query_one("#x-picker").options]
        assert any("index" in lbl for lbl in x_labels)
        assert any("walltime" in lbl for lbl in x_labels)
        await pilot.press("escape")
        await settle(pilot, 2)

        # Selecting runs on 1: Runs filters 2: Plots to that subset; `u` clears back to all sweep runs.
        await pilot.press("1")
        await settle(pilot, 4)
        await pilot.press("space", "down", "space")
        await settle(pilot, 4)
        await pilot.press("2")
        await settle(pilot, 6)
        assert len(screen.plots_pane.snapshots) == 2
        await pilot.press("u")
        await settle(pilot, 6)
        assert len(screen.plots_pane.snapshots) == 4

        # Switch to Overview tab (`3`): shows true best run and config tree.
        await pilot.press("3")
        await settle(pilot, 5)
        text = screen_text(app)
        assert "run-4 (r4) = 0.4" in text
        assert "↑ maximize" in text
        tree = screen.query_one("#sweep-config", Tree)
        assert tree.root.children

        # Cancel sweep asks for confirmation first; pressing n cancels dialog without writing.
        await pilot.press("C")
        await settle(pilot)
        assert isinstance(app.screen, ConfirmDialog)
        await pilot.press("n")
        await settle(pilot)
        assert not any(w[0] == "sweep_state" for w in app.client.writes)

        # Confirm Pause.
        await pilot.press("P")
        await settle(pilot)
        await pilot.press("y")
        await settle(pilot, 6)
        assert ("sweep_state", "sw1", "PAUSED") in app.client.writes


async def test_compare_screen_offers_cross_run_kinds_and_single_run_shows_placeholder():
    app = make_sweep_app()
    async with app.run_test(size=(150, 50)) as pilot:
        await settle(pilot, 5)
        await pilot.press("enter")
        await settle(pilot, 6)
        await pilot.press("space", "down", "space", "c")
        await settle(pilot, 8)
        assert isinstance(app.screen, CompareScreen)
        await pilot.press("4")
        await settle(pilot, 6)
        await pilot.press("a")
        await settle(pilot)
        assert isinstance(app.screen, ChartKindDialog)
        opts = app.screen.query_one("#kinds", OptionList)
        labels = [str(opts.get_option_at_index(i).prompt).split(" — ")[0] for i in range(opts.option_count)]
        assert labels[-3:] == ["Parallel coordinates", "Scatter plot", "PCA plot"]
        await pilot.press("escape")
        await settle(pilot)

        # Persist a cross-run chart in the project layout and confirm single-run ChartsPane handles it cleanly.
        key = project_key("me", "alpha")
        store = LayoutStore()
        custom = store.load(key)
        custom.panels.append("Cross")
        custom.added["Cross"] = [
            ChartSpec(y="metric:score", kind=PARALLEL, more=("param:lr", "param:dropout"), higher_is_better=True),
            ChartSpec(y="metric:score", x="param:lr", kind=SCATTER, regression=True, pareto="max"),
            ChartSpec(y="metric:score", kind=PCA, more=("param:lr", "param:dropout"), higher_is_better=True),
        ]
        store.save(key, custom)
        await pilot.press("escape")
        await settle(pilot, 4)
        await pilot.press("enter")  # RunScreen
        await settle(pilot, 5)
        await pilot.press("3")  # Charts tab
        await settle(pilot, 6)
        panels = app.screen.query_one("#panels", OptionList)
        cross_idx = next(i for i in range(panels.option_count) if str(panels.get_option_at_index(i).prompt).startswith("Cross"))
        panels.highlighted = cross_idx
        await settle(pilot, 6)
        assert len(list(app.screen.query(CrossRunUnavailableView))) == 3


class HostileSweepClient(SweepFakeClient):
    SWEEPS = {
        ("me", "alpha"): [
            SweepInfo(
                id="sw[/x]",
                name="sweep [bold] [/oops]",
                state="RUNNING",
                method="bayes",
                metric_name="metric[/m]",
                metric_goal="maximize",
                parameters=(SweepParam("param[0] [/p]", "uniform", 0.0, 1.0),),
                run_count=2,
            )
        ]
    }
    RUNS = {
        ("me", "alpha"): [
            RunInfo("h1", "run [/a]", "finished", "2024-05-01T12:00:00", "2024-05-01T10:00:00", "", (), "", "sw[/x]"),
            RunInfo("h2", "run [/b]", "finished", "2024-05-01T12:01:00", "2024-05-01T10:01:00", "", (), "", "sw[/x]"),
        ]
    }
    RUN_CONFIGS = {
        "h1": {"param[0] [/p]": 0.1},
        "h2": {"param[0] [/p]": 0.9},
    }
    RUN_VALUES = {
        "h1": {"metric[/m]": 0.2},
        "h2": {"metric[/m]": 0.8},
    }


async def test_hostile_bracketed_sweep_names_do_not_crash():
    app = make_sweep_app(HostileSweepClient)
    async with app.run_test(size=(150, 50)) as pilot:
        await settle(pilot, 5)
        await pilot.press("enter")
        await settle(pilot, 6)
        await pilot.press("x")
        await settle(pilot, 6)
        assert "sweep [bold] [/oops]" in screen_text(app)
        await pilot.press("enter")
        await settle(pilot, 8)
        assert "sweep [bold] [/oops]" in screen_text(app)
        await pilot.press("2")
        await settle(pilot, 6)
        await pilot.press("3")
        await settle(pilot, 5)
        assert "metric[/m]" in screen_text(app)


async def test_parallel_coords_lifecycle_no_matches_on_concurrent_sync_and_mid_prune():
    from wandb_cli_tool.sweeps import build_sweep_panels

    snaps = [
        RunSnapshot(RunInfo("r1", "r1", "finished", "", "", "", ()), {"lr": 0.01, "d": 0.1}, {"score": 0.5}, index=0),
        RunSnapshot(RunInfo("r2", "r2", "finished", "", "", "", ()), {"lr": 0.1, "d": 0.2}, {"score": 0.9}, index=1),
    ]
    sw = SweepInfo("sw1", "sw1", "RUNNING", "bayes", "score", "maximize", (SweepParam("lr"), SweepParam("d")))
    pc_spec = ChartSpec(y="metric:score", kind=PARALLEL, more=("param:lr", "param:d"), higher_is_better=True)
    sc_spec = ChartSpec(y="metric:score", x="param:lr", kind=SCATTER, regression=True, pareto="max")
    pca_spec = ChartSpec(y="metric:score", kind=PCA, more=("param:lr", "param:d"), higher_is_better=True)

    app = make_sweep_app()
    errors: list[Exception] = []
    app._handle_exception = errors.append

    async with app.run_test(size=(150, 50)) as pilot:
        await settle(pilot, 3)

        # 1. Calling show() before mount defers rendering cleanly until on_mount.
        box = Vertical(id="premount-box")
        await app.screen.mount(box)
        pc_pre = ParallelCoordsView(pc_spec, 0)
        sc_pre = ScatterPlotView(sc_spec, 1)
        pca_pre = PCAPlotView(pca_spec, 2)
        pc_pre.show(snaps)
        sc_pre.show(snaps)
        pca_pre.show(snaps)
        await box.mount_all([pc_pre, sc_pre, pca_pre])
        await settle(pilot, 4)
        assert pc_pre.data is not None and pc_pre.data.shown_runs == 2
        assert sc_pre.data is not None and sc_pre.data.shown_runs == 2
        assert pca_pre.data is not None and pca_pre.data.shown_runs == 2
        await box.remove_children()
        await settle(pilot, 3)

        # 2. Mid-prune window: callbacks queued by show() fire while children are half-removed.
        v = ParallelCoordsView(pc_spec, 0)
        await box.mount(v)
        await settle(pilot, 2)
        v.show(snaps)
        v.show(snaps)
        await asyncio.sleep(0)
        rem = box.remove_children()
        saw_window = False
        for _ in range(5):
            await asyncio.sleep(0)
            if v.is_attached and not list(v.query("#axis-hdr")):
                saw_window = True
                await app.screen._invoke_and_clear_callbacks()
                v.on_resize()
                v._schedule_hires_render()
                break
        await rem
        assert saw_window
        assert errors == []

        # 3. Concurrent set_snapshots calls on CrossRunPlotsPane are serialized with no NoMatches.
        class PaneScreen(Screen):
            def compose(self):
                yield CrossRunPlotsPane("sweep:me/alpha/sw1", lambda sn: build_sweep_panels(sw, sn), id="p")

        pane_screen = PaneScreen()
        await app.push_screen(pane_screen)
        await settle(pilot, 3)
        pane = pane_screen.query_one("#p", CrossRunPlotsPane)
        await asyncio.gather(
            pane.set_snapshots(snaps, sweep=sw),
            pane.set_snapshots(snaps, sweep=sw),
            pane.set_snapshots(snaps, sweep=sw),
        )
        await settle(pilot, 4)
        await app.pop_screen()
        await settle(pilot, 3)
        assert errors == []

        # 4. Rapid tab & panel switching on SweepScreen produces zero unhandled exceptions.
        await pilot.press("enter")  # alpha
        await settle(pilot, 6)
        await pilot.press("x")  # sweeps
        await settle(pilot, 6)
        await pilot.press("enter")  # sw1
        await settle(pilot, 6)
        await pilot.press("2", "down", "up", "1", "2")
        await settle(pilot, 8)
        assert errors == []


async def test_hires_parallel_coords_viewer_survives_terminal_resize_and_cleans_up_on_close():
    from PIL import Image as PILImage

    from wandb_cli_tool.screens.image_viewer import ImageViewerScreen, ZoomableImage

    app = make_sweep_app()
    errors: list[Exception] = []
    app._handle_exception = errors.append

    async with app.run_test(size=(120, 40)) as pilot:
        await settle(pilot, 5)
        await pilot.press("enter")  # alpha
        await settle(pilot, 6)
        await pilot.press("x")  # sweeps
        await settle(pilot, 6)
        await pilot.press("enter")  # sw1
        await settle(pilot, 8)
        assert isinstance(app.screen, SweepScreen)

        await pilot.press("2")
        await settle(pilot, 8)
        pc = app.screen.query_one(ParallelCoordsView)
        pc.focus()
        await settle(pilot, 2)
        await pilot.press("h")
        await settle(pilot, 10)
        opened_viewer_path = pc._hires_viewer_path
        assert opened_viewer_path is not None and opened_viewer_path.is_file()

        await pilot.press("enter")
        await settle(pilot, 6)
        assert isinstance(app.screen, ImageViewerScreen)
        zoom = app.screen.query_one(ZoomableImage)
        assert isinstance(zoom.image_widget.image, PILImage.Image)
        assert opened_viewer_path.is_file()

        # Resize terminal multiple times while ImageViewerScreen is open so the underlying
        # ParallelCoordsView re-renders a newer high-res file underneath.
        await pilot.resize_terminal(165, 55)
        await asyncio.sleep(0.25)
        await settle(pilot, 10)
        await pilot.resize_terminal(135, 45)
        await asyncio.sleep(0.25)
        await settle(pilot, 10)
        await pilot.press("plus", "minus")
        await settle(pilot, 4)

        assert pc._hires_viewer_path != opened_viewer_path
        assert opened_viewer_path.is_file()
        assert errors == []

        # Closing the viewer releases and deletes the old pinned file while keeping the latest.
        await pilot.press("escape")
        await settle(pilot, 6)
        assert not opened_viewer_path.exists()
        assert pc._hires_viewer_path is not None and pc._hires_viewer_path.is_file()
        assert errors == []


async def test_hires_toggle_and_defaults_for_scatter_line_and_compare_plots():
    from textual.widgets import Checkbox

    from wandb_cli_tool.screens.chart_dialogs import ChartOptionsDialog
    from wandb_cli_tool.screens.chart_widgets import ChartView
    from wandb_cli_tool.screens.compare_widgets import ComparePlotView
    from wandb_cli_tool.screens.cross_dialogs import ScatterDialog
    from wandb_cli_tool.screens.image_viewer import ImageViewerScreen
    from wandb_cli_tool.screens.run import RunScreen

    app = make_sweep_app()
    errors: list[Exception] = []
    app._handle_exception = errors.append

    async with app.run_test(size=(140, 48)) as pilot:
        await settle(pilot, 5)
        await pilot.press("enter")  # alpha
        await settle(pilot, 6)

        # 1. ScatterPlotView high-res defaults to False, toggles via `h`, persists, opens ImageViewerScreen.
        await pilot.press("x")
        await settle(pilot, 6)
        await pilot.press("enter")  # sw1
        await settle(pilot, 8)
        await pilot.press("2")
        await settle(pilot, 8)
        sc = app.screen.query_one(ScatterPlotView)
        assert sc.spec.hires is False and sc.toggle_state("toggle_hires") is False
        sc.focus()
        await settle(pilot, 2)
        await pilot.press("o")
        await settle(pilot, 3)
        assert isinstance(app.screen, ScatterDialog)
        assert app.screen.query_one("#hires", Checkbox).value is False
        await pilot.press("escape")
        await settle(pilot, 2)
        await pilot.press("h")
        await settle(pilot, 10)
        assert sc.spec.hires is True and sc.toggle_state("toggle_hires") is True
        await pilot.press("enter")
        await settle(pilot, 6)
        assert isinstance(app.screen, ImageViewerScreen)
        await pilot.press("escape")
        await settle(pilot, 4)
        await pilot.press("h")
        await settle(pilot, 4)
        assert sc.spec.hires is False

        # Back to RunsScreen -> RunScreen (Charts tab): ChartView high-res defaults to False and toggles via `h`.
        await pilot.press("escape", "escape")
        await settle(pilot, 4)
        await pilot.press("enter")  # RunScreen
        await settle(pilot, 6)
        assert isinstance(app.screen, RunScreen)
        await pilot.press("3")
        await settle(pilot, 6)
        panels = app.screen.query_one("#panels", OptionList)
        trainer_idx = next(i for i in range(panels.option_count) if str(panels.get_option_at_index(i).prompt).startswith("trainer"))
        panels.highlighted = trainer_idx
        await settle(pilot, 6)
        cv = app.screen.query(ChartView).first()
        assert cv.spec.hires is False and cv.toggle_state("toggle_hires") is False
        cv.focus()
        await settle(pilot, 2)
        await pilot.press("o")
        await settle(pilot, 3)
        assert isinstance(app.screen, ChartOptionsDialog)
        assert app.screen.query_one("#hires", Checkbox).value is False
        await pilot.press("escape")
        await settle(pilot, 2)
        await pilot.press("h")
        await settle(pilot, 10)
        assert cv.spec.hires is True and cv.toggle_state("toggle_hires") is True
        assert cv._hires_viewer_path is not None and cv._hires_viewer_path.is_file()
        await pilot.press("enter")
        await settle(pilot, 6)
        assert isinstance(app.screen, ImageViewerScreen)
        await pilot.press("escape")
        await settle(pilot, 4)
        await pilot.press("h")
        await settle(pilot, 4)
        assert cv.spec.hires is False

        # CompareScreen: ComparePlotView toggles high-res via `h` and opens ImageViewerScreen.
        await pilot.press("escape")
        await settle(pilot, 4)
        await pilot.press("space", "down", "space", "c")
        await settle(pilot, 8)
        assert isinstance(app.screen, CompareScreen)
        await pilot.press("4")
        await settle(pilot, 6)
        c_panels = app.screen.query_one("#panels", OptionList)
        c_trainer = next(i for i in range(c_panels.option_count) if str(c_panels.get_option_at_index(i).prompt).startswith("trainer"))
        c_panels.highlighted = c_trainer
        await settle(pilot, 6)
        cp = app.screen.query(ComparePlotView).first()
        assert cp.toggle_state("toggle_hires") is False
        cp.focus()
        await settle(pilot, 2)
        await pilot.press("h")
        await settle(pilot, 10)
        assert cp.toggle_state("toggle_hires") is True
        await pilot.press("enter")
        await settle(pilot, 6)
        assert isinstance(app.screen, ImageViewerScreen)
        await pilot.press("escape")
        await settle(pilot, 4)
        assert errors == []


async def test_pca_hires_yaxis_placement_and_centered_colormap():
    from textual.widgets import Checkbox, Input

    from wandb_cli_tool.screens.chart_widgets import CachedPlotextPlot
    from wandb_cli_tool.screens.cross_dialogs import PCADialog
    from wandb_cli_tool.screens.image_viewer import ImageViewerScreen

    app = make_sweep_app()
    errors: list[Exception] = []
    app._handle_exception = errors.append

    async with app.run_test(size=(140, 48)) as pilot:
        await settle(pilot, 5)
        await pilot.press("enter")
        await settle(pilot, 6)
        await pilot.press("x")
        await settle(pilot, 6)
        await pilot.press("enter")  # sw1
        await settle(pilot, 8)
        await pilot.press("2")
        await settle(pilot, 8)

        # In Braille PCA plot: PC2 is placed vertically on the Y-axis, NOT on the bottom PC1 line.
        pca = app.screen.query_one(PCAPlotView)
        plot = pca.query_one("#plot", CachedPlotextPlot)
        assert plot.y_axis_title.startswith("PC2")
        rendered_plain = plot._render_plot().plain
        last_line = rendered_plain.splitlines()[-1]
        assert "PC1" in last_line and "PC2" not in last_line

        # Colormap underneath Scatter & PCA has 1-row top margin.
        sc = app.screen.query_one(ScatterPlotView)
        assert sc.query_one("#grad-bar").styles.margin.top == 1
        assert pca.query_one("#grad-bar").styles.margin.top == 1

        # PCA dialog offers high-res (default False), font size, and custom X/Y axis labels.
        pca.focus()
        await settle(pilot, 2)
        assert pca.spec.hires is False and pca.toggle_state("toggle_hires") is False
        await pilot.press("o")
        await settle(pilot, 3)
        assert isinstance(app.screen, PCADialog)
        assert app.screen.query_one("#hires", Checkbox).value is False
        assert app.screen.query_one("#font-size", Input).value == ""
        app.screen.query_one("#xlabel", Input).value = "Comp 1"
        app.screen.query_one("#ylabel", Input).value = "Comp 2"
        app.screen.query_one("#font-size", Input).value = "18"
        app.screen.query_one("#hires", Checkbox).value = True
        await pilot.click("#ok")
        await settle(pilot, 10)

        pca = app.screen.query_one(PCAPlotView)
        assert pca.spec.hires is True
        assert pca.spec.opts.xlabel == "Comp 1"
        assert pca.spec.opts.ylabel == "Comp 2"
        assert pca.spec.opts.font_size == 18.0
        assert pca._hires_viewer_path is not None and pca._hires_viewer_path.is_file()
        pca.focus()
        await settle(pilot, 2)
        await pilot.press("enter")
        await settle(pilot, 6)
        assert isinstance(app.screen, ImageViewerScreen)
        await pilot.press("escape")
        await settle(pilot, 4)
        assert errors == []


async def test_sweep_sort_dialog_best_run_header_width_and_progress_bar():
    from wandb_cli_tool.screens.run import RunScreen
    from wandb_cli_tool.screens.sweep import SweepSortDialog

    app = make_sweep_app()
    async with app.run_test(size=(150, 48)) as pilot:
        await settle(pilot, 5)
        await pilot.press("enter")
        await settle(pilot, 6)
        await pilot.press("x")
        await settle(pilot, 6)
        await pilot.press("enter")  # sw1 (4 / 10 runs, maximize score)
        await settle(pilot, 8)
        screen = app.screen
        assert isinstance(screen, SweepScreen)

        # Header arrow is not truncated by narrow column content width.
        table = screen.query_one("#sweep-runs", DataTable)
        obj_col = next(c for k, c in table.columns.items() if str(k.value) == "Objective")
        assert str(obj_col.label) == "Objective ↓"
        assert obj_col.content_width >= obj_col.label.cell_len

        # `s` opens SweepSortDialog; selecting Objective flips ascending.
        await pilot.press("s")
        await settle(pilot, 3)
        assert isinstance(app.screen, SweepSortDialog)
        await pilot.press("enter")  # flip Objective ↓ -> ↑
        await settle(pilot, 4)
        assert str(table.get_row_at(0)[2]) == "0.1"  # lowest score first

        # Overview shows progress bar (4 / 10  40%).
        await pilot.press("3")
        await settle(pilot, 3)
        ov_text = screen_text(app)
        assert "4 / 10" in ov_text and "40%" in ov_text and "━" in ov_text

        # `b` opens best run (r4, score 0.4).
        await pilot.press("b")
        await settle(pilot, 6)
        assert isinstance(app.screen, RunScreen)
        assert app.screen.ref.id == "r4"

        # Pressing `x` on a run entered from its sweep pops right back to that SweepScreen.
        await pilot.press("x")
        await settle(pilot, 4)
        assert isinstance(app.screen, SweepScreen)
        assert app.screen.sweep_id == "sw1"
