from textual.widgets import Input, OptionList

from chart_helpers import add_plot, new_panel, settle
from conftest import FakeClient
from test_compare_screen import compare
from test_run_screens import open_charts, panel_labels
from wandb_cli_tool import config
from wandb_cli_tool.app import WandbCliApp
from wandb_cli_tool.config import Credentials
from wandb_cli_tool.layout_store import LayoutStore, project_key
from wandb_cli_tool.screens.chart_dialogs import ChartOptionsDialog
from wandb_cli_tool.screens.chart_widgets import ChartView
from wandb_cli_tool.screens.compare_widgets import ComparePlotView
from wandb_cli_tool.screens.keybar import KeyBar


def key_bar(app) -> str:
    return app.screen.query_one(KeyBar).query_one("KeyLine").render().plain.replace("\xa0", " ")


async def test_pinning_panels_and_charts_on_run_screen_reorders_and_persists():
    config.save(Credentials("k", "me"))
    app = WandbCliApp(client_factory=FakeClient)
    async with app.run_test(size=(130, 45)) as pilot:
        screen = await open_charts(pilot)
        assert [l.split(" (")[0] for l in panel_labels(screen)] == [
            "System", "trainer", "val", "Other", "Tables", "Images",
        ]
        assert "p Pin panel" in key_bar(app)

        # Pin "Other" -> moves to top with ★ prefix
        await pilot.press("down", "down", "down")
        await settle(pilot, 5)
        assert screen.selected == 3
        await pilot.press("p")
        await settle(pilot, 4)
        labels = panel_labels(screen)
        assert labels[0].startswith("★ Other") and screen.selected == 0
        assert "p Unpin panel" in key_bar(app)

        # Pin "trainer" -> becomes second pinned panel
        await pilot.press("down", "down")
        await settle(pilot, 5)
        await pilot.press("p")
        await settle(pilot, 5)
        assert [l.split(" (")[0] for l in panel_labels(screen)[:3]] == ["★ Other", "★ trainer", "System"]
        assert screen.selected == 1

        # Add a chart to "trainer", then pin the second chart ("trainer/loss") to the top
        await add_plot(pilot, (False, "acc"))
        charts = list(screen.query(ChartView))
        assert [c.spec.y for c in charts] == ["trainer/global_steps", "trainer/loss", "acc"]
        charts[1].focus()
        await settle(pilot)
        assert "p Pin chart" in key_bar(app)

        await pilot.press("p")
        await settle(pilot, 6)
        charts = list(screen.query(ChartView))
        assert [c.spec.y for c in charts] == ["trainer/loss", "trainer/global_steps", "acc"]
        assert str(charts[0].border_title).startswith("★ ")
        assert not str(charts[1].border_title).startswith("★ ")
        assert app.focused is charts[0]
        assert "p Unpin chart" in key_bar(app)

        # Editing the pinned chart keeps it pinned at index 0
        await pilot.press("o")
        await settle(pilot)
        assert isinstance(app.screen, ChartOptionsDialog)
        app.screen.query_one("#smooth", Input).value = "0.5"
        await pilot.click("#ok")
        await settle(pilot, 6)
        charts = list(screen.query(ChartView))
        assert charts[0].spec.y == "trainer/loss" and charts[0].spec.opts.smooth == 0.5
        assert str(charts[0].border_title).startswith("★ ")

        # Unpin chart, then re-pin to verify persistence across app restart
        await pilot.press("p")
        await settle(pilot, 6)
        assert [c.spec.y for c in screen.query(ChartView)] == ["trainer/global_steps", "trainer/loss", "acc"]
        assert "p Pin chart" in key_bar(app)
        screen.query(ChartView)[1].focus()
        await settle(pilot)
        await pilot.press("p")
        await settle(pilot, 6)

    app2 = WandbCliApp(client_factory=FakeClient)
    async with app2.run_test(size=(130, 45)) as pilot:
        screen2 = await open_charts(pilot)
        assert [l.split(" (")[0] for l in panel_labels(screen2)[:3]] == ["★ Other", "★ trainer", "System"]
        await pilot.press("down")
        await settle(pilot, 6)
        charts2 = list(screen2.query(ChartView))
        assert [c.spec.y for c in charts2] == ["trainer/loss", "trainer/global_steps", "acc"]
        assert str(charts2[0].border_title).startswith("★ ")


async def test_pinning_panels_and_charts_in_compare_screen_updates_layout():
    config.save(Credentials("k", "me"))
    app = WandbCliApp(client_factory=FakeClient)
    async with app.run_test(size=(150, 50)) as pilot:
        screen = await compare(pilot, 0, 1)
        await pilot.press("4")
        await settle(pilot, 6)
        options = screen.query_one("#panels", OptionList)
        assert str(options.get_option_at_index(1).prompt).startswith("trainer")

        await pilot.press("down")
        await settle(pilot, 5)
        assert "p Pin panel" in key_bar(app)
        await pilot.press("p")
        await settle(pilot, 4)
        assert str(options.get_option_at_index(0).prompt).startswith("★ trainer")
        assert screen.selected == 0 and "p Unpin panel" in key_bar(app)

        # Focus second chart in "trainer" and pin it
        await pilot.press("tab", "down")
        await settle(pilot)
        assert "p Pin chart" in key_bar(app)
        await pilot.press("p")
        await settle(pilot, 6)
        views = list(screen.query(ComparePlotView))
        assert [v.chart.metric for v in views] == ["trainer/loss", "trainer/global_steps"]
        assert str(views[0].border_title).startswith("★ ")
        assert "p Unpin chart" in key_bar(app)

        saved = LayoutStore().load(project_key("me", "alpha"))
        assert saved.pinned_panels == ["trainer"]
        assert saved.pinned_charts == {"trainer": ["g:0:trainer/loss"]}

        # Switching to a run screen shows the shared pins too
        await pilot.press("escape", "enter")
        await settle(pilot, 5)
        await pilot.press("3")
        await settle(pilot, 6)
        run_charts = app.screen.charts_pane
        assert run_charts.panels[0].name == "trainer"
        assert [c.y for c in run_charts.panels[0].charts] == ["trainer/loss", "trainer/global_steps"]


async def test_pinning_hostile_panel_and_metric_names_is_markup_safe():
    class HostileChartsClient(FakeClient):
        def metric_keys(self, ref):
            return ["acc", "bad[bold]/loss", "bad[bold]/z[/x]"]

    config.save(Credentials("k", "me"))
    app = WandbCliApp(client_factory=HostileChartsClient)
    async with app.run_test(size=(130, 45)) as pilot:
        screen = await open_charts(pilot)
        await new_panel(pilot, "mine[/x][red]")
        await pilot.press("p")  # pin hostile user panel
        await settle(pilot, 4)
        assert "★ mine[/x][red]" in panel_labels(screen)[0]

        idx = next(i for i, p in enumerate(screen.panels) if p.name == "bad[bold]")
        screen.query_one("#panels", OptionList).highlighted = idx
        await settle(pilot, 6)
        views = list(screen.query(ChartView))
        views[1].focus()
        await settle(pilot)
        await pilot.press("p")  # pin chart with hostile name
        await settle(pilot, 6)
        assert str(screen.query(ChartView)[0].border_title).startswith("★ ")
