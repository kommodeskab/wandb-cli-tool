"""Unit tests for UI-free cross-run visualizations: Parallel Coordinates, Scatter, PCA, and Viridis gradient."""

from __future__ import annotations

import math

import pytest

from wandb_cli_tool.api.models import RunInfo, RunSnapshot
from wandb_cli_tool.charts import ChartOptions
from wandb_cli_tool.crossplots import (
    compute_parallel_coords,
    compute_pareto_envelope,
    compute_pca,
    compute_scatter,
    distinct_run_color,
    extract_config_scalars,
    fit_linear_regression,
    gradient_hex,
    gradient_rgb,
    metric_field,
    param_field,
    score_norm,
    stagger_headers,
)


def _snap(run_id: str, cfg: dict, metrics: dict) -> RunSnapshot:
    return RunSnapshot(RunInfo(run_id, f"run-{run_id}", "finished"), cfg, metrics)


def _eval_piecewise(line, x: float) -> float:
    for (x0, y0), (x1, y1) in zip(line, line[1:]):
        if x0 - 1e-12 <= x <= x1 + 1e-12:
            if abs(x1 - x0) <= 1e-12:
                return y0
            t = (x - x0) / (x1 - x0)
            return y0 + t * (y1 - y0)
    raise AssertionError(f"x={x} outside envelope {line}")


def test_viridis_gradient_and_score_norm():
    assert gradient_rgb(0.0, dark=True) == (68, 1, 84)
    assert gradient_rgb(1.0, dark=True) == (253, 231, 37)
    assert gradient_hex(0.5, dark=True).startswith("#")
    assert score_norm(10.0, 0.0, 10.0, higher_is_better=True) == 1.0
    assert score_norm(10.0, 0.0, 10.0, higher_is_better=False) == 0.0
    assert score_norm(5.0, 5.0, 5.0, higher_is_better=True) == 0.5
    # More than 8 runs still gets distinct colors without raising.
    colors = [distinct_run_color(i, 15, dark=True) for i in range(15)]
    assert len(set(colors)) == 15


def test_extract_config_scalars_handles_nested_and_literal_dotted_keys():
    cfg = {
        "dropout": 0.2,
        "use_amp": True,
        "model": {"optimizer": {"lr": "1e-04"}},
        "flat.key": "relu",
        "layers": [64, 128],
    }
    scalars = extract_config_scalars(cfg)
    assert scalars["dropout"] == 0.2
    assert scalars["use_amp"] is True
    assert scalars["model.optimizer.lr"] == pytest.approx(1e-4)
    assert scalars["flat.key"] == "relu"
    assert "layers" not in scalars


def test_parallel_coords_filters_score_breaks_missing_and_sorts_worst_to_best():
    snaps = [
        _snap("best", {"lr": 0.01, "opt": "adam"}, {"score": 1.0}),
        _snap("mid", {"opt": "sgd"}, {"score": 0.5}),  # missing intermediate lr
        _snap("worst", {"lr": 1.0, "opt": "adam"}, {"score": 0.0}),
        _snap("noscore", {"lr": 0.1, "opt": "adam"}, {}),  # excluded: no final axis value
    ]
    data = compute_parallel_coords(
        snaps,
        (param_field("lr"), param_field("opt"), metric_field("score")),
        log_axes=(param_field("lr"),),
        higher_is_better=True,
    )
    assert data is not None
    assert data.shown_runs == 3 and data.total_runs == 4
    assert [r.run_id for r in data.runs] == ["worst", "mid", "best"]  # best drawn last (on top)
    assert data.axes[0].is_log is True and data.axes[1].categorical is True
    mid = next(r for r in data.runs if r.run_id == "mid")
    assert mid.ys[0] is None and mid.ys[1] is not None and mid.ys[2] is not None
    assert len(mid.segments) == 1 and [p[0] for p in mid.segments[0]] == [1.0, 2.0]
    best = next(r for r in data.runs if r.run_id == "best")
    assert best.color == gradient_hex(1.0, dark=True)


def test_parallel_coords_breaks_into_multiple_segments_across_middle_gap():
    snaps = [
        _snap("a", {"p1": 1.0, "p3": 2.0}, {"s": 0.8}),
        _snap("b", {"p1": 2.0, "p2": 3.0, "p3": 4.0}, {"s": 0.2}),
    ]
    data = compute_parallel_coords(
        snaps,
        (param_field("p1"), param_field("p2"), param_field("p3"), metric_field("s")),
        higher_is_better=True,
    )
    assert data is not None
    a = next(r for r in data.runs if r.run_id == "a")
    assert len(a.segments) == 2
    assert [p[0] for p in a.segments[0]] == [0.0]
    assert [p[0] for p in a.segments[1]] == [2.0, 3.0]


def test_stagger_headers_prevents_overlap_and_draws_vertical_guides():
    labels = ["temperature_2", "temperature_4", "temperature_6", "dropout", "objective"]
    cols = [2, 12, 22, 32, 42]
    lines = stagger_headers(labels, cols, width=50, max_rows=3, min_gap=2)
    assert len(lines) >= 2
    assert any("│" in line for line in lines[1:])
    assert all(len(line) <= 50 for line in lines)


def test_linear_regression_and_r_squared():
    pts = [(float(x), 2.0 * x + 1.0) for x in range(5)]
    fit = fit_linear_regression(pts)
    assert fit is not None
    assert fit.slope == pytest.approx(2.0)
    assert fit.intercept == pytest.approx(1.0)
    assert fit.r_squared == pytest.approx(1.0)

    # Zero-variance x returns None cleanly.
    assert fit_linear_regression([(1.0, 2.0), (1.0, 3.0)]) is None


def test_pareto_running_extremum_is_monotonic_and_bounds_so_far():
    pts = [
        (0.0, 1.0), (1.0, 5.0), (2.0, 2.0), (3.0, 4.0), (4.0, 6.0), (5.0, 1.0),
        (2.0, 4.2), (3.0, 0.5),
    ]
    upper = compute_pareto_envelope(pts, "max")
    lower = compute_pareto_envelope(pts, "min")
    assert upper[0][0] == 0.0 and upper[-1][0] == 5.0
    assert lower[0][0] == 0.0 and lower[-1][0] == 5.0
    # Running maximum never decreases; running minimum never increases.
    assert all(upper[i + 1][1] >= upper[i][1] - 1e-12 for i in range(len(upper) - 1))
    assert all(lower[i + 1][1] <= lower[i][1] + 1e-12 for i in range(len(lower) - 1))
    assert upper == ((0.0, 1.0), (1.0, 1.0), (1.0, 5.0), (4.0, 5.0), (4.0, 6.0), (5.0, 6.0))
    assert lower == ((0.0, 1.0), (3.0, 1.0), (3.0, 0.5), (5.0, 0.5))
    for x, y in pts:
        best_max_so_far = max(py for px, py in pts if px <= x)
        best_min_so_far = min(py for px, py in pts if px <= x)
        assert max(py for px, py in upper if px <= x) == pytest.approx(best_max_so_far)
        assert min(py for px, py in lower if px <= x) == pytest.approx(best_min_so_far)


def test_compute_scatter_modes_regression_and_log_filter():
    snaps = [
        _snap("1", {"lr": 0.0}, {"loss": 10.0, "score": 0.1}),  # dropped on logx
        _snap("2", {"lr": 0.01}, {"loss": 5.0, "score": 0.5}),
        _snap("3", {"lr": 0.1}, {"loss": 3.0, "score": 0.7}),
        _snap("4", {"lr": 1.0}, {"loss": 1.0, "score": 0.9}),
    ]
    data = compute_scatter(
        snaps,
        param_field("lr"),
        metric_field("loss"),
        ChartOptions(logx=True),
        color_mode="metric",
        color_by=metric_field("score"),
        higher_is_better=True,
        regression=True,
        pareto="min",
    )
    assert data is not None
    assert data.shown_runs == 3 and data.total_runs == 4 and data.log_dropped == 1
    assert data.regression is not None and data.regression.r_squared > 0.95
    assert len(data.pareto_line) >= 2
    assert [p.run_id for p in data.points] == ["2", "3", "4"]  # worst -> best score

    per_run = compute_scatter(snaps, param_field("lr"), metric_field("loss"), color_mode="run")
    assert per_run is not None and len({p.color for p in per_run.points}) == 4


def test_compute_pca_standardization_onehot_and_dual_gram():
    # Standard 2D PCA with mixed numeric, bool, and categorical params.
    snaps = [
        _snap("1", {"a": 1.0, "b": 100.0, "opt": "adam", "amp": True}, {"obj": 0.2}),
        _snap("2", {"a": 2.0, "b": 200.0, "opt": "adam", "amp": True}, {"obj": 0.5}),
        _snap("3", {"a": 3.0, "b": 300.0, "opt": "sgd", "amp": False}, {"obj": 0.8}),
        _snap("4", {"a": 4.0, "b": 400.0, "opt": "sgd", "amp": False}, {"obj": 0.9}),
        _snap("miss", {"a": 5.0}, {"obj": 0.95}),  # excluded: missing b/opt/amp
    ]
    res = compute_pca(
        snaps,
        (param_field("a"), param_field("b"), param_field("opt"), param_field("amp")),
        metric_field("obj"),
        higher_is_better=True,
        standardize=True,
    )
    assert res is not None
    assert res.shown_runs == 4 and res.total_runs == 5
    assert res.n_features == 5  # a, b, amp, opt=adam, opt=sgd
    assert math.isclose(res.explained_pct[0] + res.explained_pct[1], 100.0, abs_tol=1e-6)
    assert [p.run_id for p in res.points] == ["1", "2", "3", "4"]  # worst -> best

    # D > N dual Gram path (4 runs, 5 features) vs zero-variance safe handling.
    const_snaps = [
        _snap("c1", {"x": 5.0, "y": 5.0}, {"obj": 1.0}),
        _snap("c2", {"x": 5.0, "y": 5.0}, {"obj": 2.0}),
    ]
    const_res = compute_pca(const_snaps, (param_field("x"), param_field("y")), metric_field("obj"))
    assert const_res is not None
    assert const_res.explained_pct == (0.0, 0.0)
    assert all(p.pc1 == 0.0 and p.pc2 == 0.0 for p in const_res.points)


def test_assign_run_indices_walltime_and_categorical_scatter():
    from wandb_cli_tool.crossplots import (
        INDEX_FIELD,
        WALLTIME_FIELD,
        assign_run_indices,
        available_fields,
    )

    snaps = [
        RunSnapshot(RunInfo("r_late", "late", "finished", "2024-05-01T14:00:00", "2024-05-01T13:00:00"), {"opt": "sgd"}, {"loss": 0.2}),
        RunSnapshot(RunInfo("r_first", "first", "finished", "2024-05-01T10:30:00", "2024-05-01T10:00:00"), {"opt": "adam"}, {"loss": 0.8}),
        RunSnapshot(RunInfo("r_mid", "mid", "finished", "2024-05-01T12:00:00", "2024-05-01T11:30:00"), {"opt": "adam"}, {"loss": 0.5}),
    ]
    indexed = assign_run_indices(snaps)
    assert [s.index for s in indexed] == [2, 0, 1]
    # Subsetting preserves pre-assigned sweep indices.
    subset = assign_run_indices([indexed[0], indexed[2]])
    assert [s.index for s in subset] == [2, 1]

    params, metrics = available_fields(indexed)
    assert INDEX_FIELD not in params and WALLTIME_FIELD not in params
    assert INDEX_FIELD in metrics and WALLTIME_FIELD in metrics

    idx_scatter = compute_scatter(indexed, INDEX_FIELD, metric_field("loss"), pareto="min", higher_is_better=False)
    assert idx_scatter is not None
    assert sorted((p.x, p.run_id) for p in idx_scatter.points) == [(0.0, "r_first"), (1.0, "r_mid"), (2.0, "r_late")]
    assert len(idx_scatter.pareto_line) >= 2

    wt_scatter = compute_scatter(indexed, WALLTIME_FIELD, metric_field("loss"), regression=True)
    assert wt_scatter is not None
    assert len(wt_scatter.x_ticks) == 5 and all(":" in lbl for _, lbl in wt_scatter.x_ticks)
    assert wt_scatter.regression is not None

    cat_scatter = compute_scatter(indexed, param_field("opt"), metric_field("loss"), regression=True)
    assert cat_scatter is not None and cat_scatter.x_categorical is True
    assert cat_scatter.x_ticks == ((0.0, "adam"), (1.0, "sgd"))


def test_render_parallel_coords_pil_dimensions_and_themes():
    from PIL import Image

    from wandb_cli_tool.parallel_hires import render_parallel_coords_pil

    snaps = [
        _snap("1", {"lr": 1e-4, "opt": "adam", "param[0] [/x]": 0.1}, {"score": 0.2}),
        _snap("2", {"lr": 1e-3, "opt": "sgd", "param[0] [/x]": 0.5}, {"score": 0.7}),
        _snap("3", {"lr": 1e-2, "opt": "adam", "param[0] [/x]": 0.9}, {"score": 0.95}),
    ]
    data = compute_parallel_coords(
        snaps,
        (param_field("lr"), param_field("opt"), param_field("param[0] [/x]"), metric_field("score")),
        log_axes=(param_field("lr"),),
        higher_is_better=True,
    )
    assert data is not None
    for dark in (True, False):
        img = render_parallel_coords_pil(data, 640, 320, dark=dark)
        assert isinstance(img, Image.Image)
        assert img.mode == "RGB"
        assert img.size == (640, 320)


def test_render_scatter_and_line_plot_pil_themes_and_options():
    from PIL import Image

    from wandb_cli_tool.parallel_hires import render_line_plot_pil, render_scatter_pil

    snaps = [
        _snap("1", {"lr": 1e-4}, {"loss": 2.0, "score": 0.2}),
        _snap("2", {"lr": 1e-3}, {"loss": 1.1, "score": 0.7}),
        _snap("3", {"lr": 1e-2}, {"loss": 0.6, "score": 0.95}),
    ]
    sc_data = compute_scatter(
        snaps,
        param_field("lr"),
        metric_field("loss"),
        ChartOptions(logx=True, grid=True),
        color_mode="metric",
        color_by=metric_field("score"),
        higher_is_better=True,
        regression=True,
        pareto="min",
    )
    assert sc_data is not None
    for dark in (True, False):
        sc_img = render_scatter_pil(
            sc_data, "lr", "loss", ChartOptions(logx=True, grid=True), 640, 320,
            color_label="score", dark=dark,
        )
        assert isinstance(sc_img, Image.Image) and sc_img.mode == "RGB" and sc_img.size == (640, 320)

        line_img = render_line_plot_pil(
            [("#1f77b4", [(0.0, 1.0), (1.0, 0.5), (2.0, 0.2)]), ("#ff7f0e", [(1.0, 0.8)])],
            "Step",
            ChartOptions(grid=True, xlabel="Epoch", ylabel="Loss", font_size=18.0),
            640,
            320,
            y_label="Loss",
            legend_items=[("#1f77b4", "loss"), ("#ff7f0e", "val_loss")],
            dark=dark,
        )
        assert isinstance(line_img, Image.Image) and line_img.mode == "RGB" and line_img.size == (640, 320)


def test_render_pca_pil_and_font_size_scaling():
    from PIL import Image

    from wandb_cli_tool.parallel_hires import _resolve_fonts, render_pca_pil

    snaps = [
        _snap("1", {"a": 1.0, "b": 2.0}, {"obj": 0.2}),
        _snap("2", {"a": 2.0, "b": 3.5}, {"obj": 0.6}),
        _snap("3", {"a": 3.0, "b": 5.0}, {"obj": 0.9}),
    ]
    pca_data = compute_pca(snaps, (param_field("a"), param_field("b")), metric_field("obj"), higher_is_better=True)
    assert pca_data is not None
    _, _, t_small, k_small = _resolve_fonts(10.0, cell_h=20.0)
    _, _, t_big, k_big = _resolve_fonts(24.0, cell_h=20.0)
    assert t_big > t_small and k_big > k_small
    for dark in (True, False):
        img = render_pca_pil(
            pca_data, "Custom PC1", "Custom PC2",
            ChartOptions(grid=True, font_size=18.0),
            640, 360, color_label="obj", dark=dark,
        )
        assert isinstance(img, Image.Image) and img.mode == "RGB" and img.size == (640, 360)


def test_hires_font_renders_superscript_and_uncropped_descenders():
    from wandb_cli_tool.parallel_hires import _load_font, _render_text_rgba

    font = _load_font(28)
    # _render_text_rgba pads around the exact textbbox so descenders like 'y' and 'g' never clip.
    img = _render_text_rgba("accuracy (R²)", font, (255, 255, 255, 255), pad=8)
    assert img.mode == "RGBA" and img.width > 40 and img.height > 20
    # Top/bottom/left/right 1px outer borders remain fully transparent (no glyph clipped against edge).
    alpha = img.getchannel("A")
    w, h = img.size
    for x in range(w):
        assert alpha.getpixel((x, 0)) == 0
        assert alpha.getpixel((x, h - 1)) == 0
    for y in range(h):
        assert alpha.getpixel((0, y)) == 0
        assert alpha.getpixel((w - 1, y)) == 0


def test_sixelimage_import_safe_with_non_tty_stdin():
    import subprocess, sys

    code = "import wandb_cli_tool.screens.sixelimage as s; print('OK', s.BEST_IMAGE.__name__)"
    proc = subprocess.run(
        [sys.executable, "-c", code],
        input="",
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert proc.returncode == 0, proc.stderr
    assert "OK " in proc.stdout
