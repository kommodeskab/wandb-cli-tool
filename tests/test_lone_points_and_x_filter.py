"""A searchable single-choice dropdown for axis/field pickers, and lone points drawn as large dots."""

from textual.app import App
from textual.widgets import Input, OptionList

from wandb_cli_tool.charts import ChartSpec
from wandb_cli_tool.compare import CompareChart
from wandb_cli_tool.palette import hex_to_rgb
from wandb_cli_tool.screens.chart_dialogs import XAxisPicker
from wandb_cli_tool.screens.chart_widgets import LONE_POINT_MARKER, ChartView
from wandb_cli_tool.screens.compare_widgets import ComparePlotView

from chart_helpers import settle

CHOICES = [("Step", "_step"), ("Runtime", "_runtime"), ("train/acc", "train/acc"), ("val/acc", "val/acc"), ("lr [/x]", "lr")]


def shown(picker):
    """Values currently listed in the dropdown OptionList and whether it is open."""
    choices = picker.query_one("#x-choices", OptionList)
    return list(picker._shown_values), choices.display


async def test_x_axis_is_a_filterable_dropdown():
    class Host(App):
        def compose(self):
            yield XAxisPicker(CHOICES, "val/acc")

    app = Host()
    async with app.run_test() as pilot:
        picker = app.query_one(XAxisPicker)
        inp = picker.query_one("#x-filter", Input)
        choices = picker.query_one("#x-choices", OptionList)
        # Collapsed by default, showing the selected option's name in the input.
        assert picker.value == "val/acc"
        assert inp.value == "val/acc"
        assert choices.display is False

        # Typing opens and filters the dropdown case-insensitively.
        inp.value = "ACC"
        await settle(pilot)
        assert shown(picker) == (["train/acc", "val/acc"], True)
        # Picking from the filtered list puts its label in the box and collapses the dropdown.
        choices.highlighted = 0
        picker._pick_index(0)
        await settle(pilot)
        assert picker.value == "train/acc"
        assert inp.value == "train/acc"
        assert choices.display is False

        # Bracketed names are literal text.
        inp.value = "[/x"
        await settle(pilot)
        assert shown(picker) == (["lr"], True)
        picker._pick_index(0)
        await settle(pilot)
        assert picker.value == "lr"
        assert inp.value == "lr [/x]"
        assert choices.display is False

        # Clearing the input leaves value as None until a choice is picked or cancelled.
        inp.value = ""
        await settle(pilot)
        assert picker.value is None
        assert choices.display is True
        assert picker._shown_values == [v for _, v in CHOICES]

        # Escape cancels filtering and restores the previously committed value.
        await pilot.press("escape")
        await settle(pilot)
        assert picker.value == "lr"
        assert inp.value == "lr [/x]"
        assert choices.display is False


async def test_typing_in_the_x_dropdown_and_picking_with_enter():
    class Host(App):
        def compose(self):
            yield XAxisPicker(CHOICES, "_step")

    app = Host()
    async with app.run_test() as pilot:
        picker = app.query_one(XAxisPicker)
        inp = picker.query_one("#x-filter", Input)
        inp.focus()
        await settle(pilot)
        await pilot.press(*"val", "enter")
        await settle(pilot)
        assert picker.value == "val/acc"
        assert inp.value == "val/acc"
        assert picker.query_one("#x-choices", OptionList).display is False

        # Arrow down opens dropdown and moves selection; Enter picks it.
        await pilot.press("down", "down", "enter")
        await settle(pilot)
        assert picker.query_one("#x-choices", OptionList).display is False
        assert picker.value == "lr"
        assert inp.value == "lr [/x]"


async def test_x_axis_choices_can_change():
    class Host(App):
        def compose(self):
            yield XAxisPicker(CHOICES, "_step")

    app = Host()
    async with app.run_test() as pilot:
        picker = app.query_one(XAxisPicker)
        picker.set_choices([("Runtime", "_runtime"), ("Wall time", "_timestamp")])
        await settle(pilot)
        assert picker.value == "_runtime"
        assert picker.query_one("#x-filter", Input).value == "Runtime"
        picker.open_dropdown()
        await settle(pilot)
        assert shown(picker) == (["_runtime", "_timestamp"], True)


async def test_a_plot_needs_an_x_axis(make_app):
    from wandb_cli_tool import config
    from wandb_cli_tool.config import Credentials
    from chart_helpers import pick, start_add
    from test_run_screens import open_charts

    config.save(Credentials("k", "me"))
    app = make_app()
    async with app.run_test(size=(130, 45)) as pilot:
        await open_charts(pilot)
        dialog = await start_add(pilot, "plot")
        await pick(pilot, dialog, (False, "acc"))
        dialog.query_one("#x-filter", Input).value = ""
        await settle(pilot)
        await pilot.click("#ok")
        await settle(pilot)
        assert app.screen is dialog and "Choose an x-axis." in str(dialog.query_one("#plot-error").render())


def spy(monkeypatch, plt):
    calls = []
    for name in ("plot", "scatter"):
        original = getattr(plt, name)
        monkeypatch.setattr(plt, name, lambda *a, _o=original, _n=name, **k: (calls.append((_n, a, k)), _o(*a, **k))[1])
    return calls


async def test_a_series_with_one_point_is_a_large_dot_drawn_on_top(monkeypatch):
    class Host(App):
        def compose(self):
            yield ChartView(ChartSpec("a", more=("b",)), 0)

    app = Host()
    async with app.run_test(size=(80, 30)) as pilot:
        view = app.query_one(ChartView)
        calls = spy(monkeypatch, view.plt)
        view.show({"a": [(1.0, 1.5)], "b": [(0.0, 1.0), (2.0, 2.0)]})
        await settle(pilot)
        assert [name for name, _, _ in calls] == ["plot", "scatter"]  # the dot is drawn last
        _, args, options = calls[-1]
        assert args == ([1.0], [1.5]) and options["marker"] == LONE_POINT_MARKER and options["label"] == "a"
        assert LONE_POINT_MARKER in view.plt.build()


async def test_a_compared_run_with_one_point_is_a_large_dot(monkeypatch):
    class Host(App):
        def compose(self):
            yield ComparePlotView(CompareChart("plot", ("loss",), title="loss"), 0, ["r1", "r2"])

    app = Host()
    async with app.run_test(size=(80, 30)) as pilot:
        view = app.query_one(ComparePlotView)
        calls = spy(monkeypatch, view.plt)
        view.show({0: [(5.0, 0.5)], 1: [(0.0, 1.0), (10.0, 0.2)]}, single=False)
        await settle(pilot)
        assert [name for name, _, _ in calls] == ["plot", "scatter"]
        _, args, options = calls[-1]
        assert args == ([5.0], [0.5]) and options["marker"] == LONE_POINT_MARKER
        assert options["color"] == hex_to_rgb(view._colors()[0])
