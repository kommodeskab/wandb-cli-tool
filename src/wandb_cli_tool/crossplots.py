"""Cross-run visualizations math and data preparation: Parallel Coordinates, Scatter (OLS + Pareto
convex-hull envelope), PCA (pure-Python Jacobi eigendecomposition), and Viridis color gradient.
UI-free; zero dependency on numpy."""

from __future__ import annotations

import colorsys
import math
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from typing import Any, Collection, Mapping, Sequence

from .api.models import RunSnapshot, SweepInfo
from .charts import ChartOptions
from .formatting import parse_time
from .palette import MAX_SERIES, series_color
from .runsort import natural_key
from .series import Point

PARAM_PREFIX = "param:"
METRIC_PREFIX = "metric:"
RUN_PREFIX = "run:"
INDEX_FIELD = "run:index"
WALLTIME_FIELD = "run:walltime"
RUNTIME_FIELD = "metric:_runtime"
MAX_CATEGORY_LEN = 40
MAX_HEADER_ROWS = 3

# Perceptually uniform Viridis-style ramp: bad (purple) -> teal -> good (yellow-green).
VIRIDIS_STOPS_DARK: tuple[tuple[int, int, int], ...] = (
    (68, 1, 84),
    (59, 82, 139),
    (33, 145, 140),
    (94, 201, 98),
    (253, 231, 37),
)
# Slightly deeper gold high end so points remain readable on light terminal backgrounds.
VIRIDIS_STOPS_LIGHT: tuple[tuple[int, int, int], ...] = (
    (68, 1, 84),
    (53, 95, 141),
    (31, 135, 128),
    (62, 168, 72),
    (214, 172, 0),
)


# ---- field keys & extraction ---------------------------------------------------------------


def param_field(name: str) -> str:
    return name if name.startswith(PARAM_PREFIX) else f"{PARAM_PREFIX}{name}"


def metric_field(name: str) -> str:
    return name if name.startswith(METRIC_PREFIX) else f"{METRIC_PREFIX}{name}"


def parse_field(field: str, metric_names: Collection[str] = ()) -> tuple[str, str]:
    """Return `("param" | "metric" | "run", bare_name)` for a prefixed or bare field key."""
    if field.startswith(PARAM_PREFIX):
        return "param", field[len(PARAM_PREFIX):]
    if field.startswith(METRIC_PREFIX):
        return "metric", field[len(METRIC_PREFIX):]
    if field.startswith(RUN_PREFIX):
        return "run", field[len(RUN_PREFIX):]
    if field in metric_names:
        return "metric", field
    return "param", field


def field_name(field: str) -> str:
    for prefix in (PARAM_PREFIX, METRIC_PREFIX, RUN_PREFIX):
        if field.startswith(prefix):
            return field[len(prefix):]
    return field


def field_short_name(field: str) -> str:
    """Compact display label: keeps last segment for long dotted/slashed paths."""
    if field == RUNTIME_FIELD:
        return "runtime (s)"
    name = field_name(field)
    for sep in ("/", "."):
        if sep in name:
            name = name.rsplit(sep, 1)[-1]
    return name


def axis_display_label(field: str) -> str:
    if field == INDEX_FIELD:
        return "index"
    if field == WALLTIME_FIELD:
        return "walltime"
    if field == RUNTIME_FIELD:
        return "runtime (s)"
    return field_short_name(field)


def assign_run_indices(snapshots: Sequence[RunSnapshot]) -> list[RunSnapshot]:
    """Assign chronological submission order indices (0 = oldest) without reordering `snapshots`.
    Preserves any pre-assigned `snapshot.index` when every snapshot already has one."""
    if not snapshots:
        return []
    if all(s.index is not None for s in snapshots):
        return list(snapshots)
    order = sorted(
        range(len(snapshots)),
        key=lambda i: (
            parse_time(snapshots[i].info.created_at) is None,
            parse_time(snapshots[i].info.created_at) or datetime.min,
            i,
        ),
    )
    index_by_pos = {pos: rank for rank, pos in enumerate(order)}
    return [
        s if s.index is not None else replace(s, index=index_by_pos[pos])
        for pos, s in enumerate(snapshots)
    ]


def _chronological_indices(snapshots: Sequence[RunSnapshot]) -> list[int]:
    indexed = assign_run_indices(snapshots)
    return [int(s.index) if s.index is not None else i for i, s in enumerate(indexed)]


def fmt_walltime_tick(ts: float, span_seconds: float) -> str:
    """Format a UTC epoch timestamp in local time, picking precision from the axis span."""
    if not math.isfinite(ts):
        return "—"
    dt = datetime.fromtimestamp(ts, tz=timezone.utc).astimezone()
    span = abs(span_seconds)
    if span < 180:
        return dt.strftime("%H:%M:%S")
    if span < 86400:
        return dt.strftime("%H:%M")
    if span < 180 * 86400:
        return dt.strftime("%m-%d %H:%M")
    return dt.strftime("%Y-%m-%d")


def _walltime_ticks(values: Sequence[float], max_ticks: int = 5) -> tuple[tuple[float, str], ...]:
    if not values:
        return ()
    lo, hi = min(values), max(values)
    if hi <= lo:
        return ((lo, fmt_walltime_tick(lo, 0.0)),)
    count = max(2, max_ticks)
    span = hi - lo
    return tuple(
        (lo + span * k / (count - 1), fmt_walltime_tick(lo + span * k / (count - 1), span))
        for k in range(count)
    )


def field_labels(fields: Sequence[str], *, short: bool = False) -> list[str]:
    """Display labels for fields; disambiguates colliding names with `[param]`/`[metric]` or full paths."""
    raw = [field_short_name(f) if short else field_name(f) for f in fields]
    if len(set(raw)) != len(raw) and short:
        raw = [field_name(f) for f in fields]
    counts: dict[str, int] = {}
    for label in raw:
        counts[label] = counts.get(label, 0) + 1
    out: list[str] = []
    for f, label in zip(fields, raw):
        if counts[label] > 1:
            kind, _ = parse_field(f)
            out.append(f"{label} [{kind}]")
        else:
            out.append(label)
    return out


def _coerce_scalar(value: Any) -> float | bool | str | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        out = float(value)
        return out if math.isfinite(out) else None
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        try:
            num = float(text)
        except ValueError:
            return text if len(text) <= MAX_CATEGORY_LEN else text[: MAX_CATEGORY_LEN - 1] + "…"
        return num if math.isfinite(num) else None
    return None


def extract_config_scalars(config: Mapping[str, Any] | None) -> dict[str, float | bool | str]:
    """Extract scalar leaves from a run config into dotted paths, preserving literal dotted keys."""
    out: dict[str, float | bool | str] = {}
    if not isinstance(config, Mapping):
        return out

    def walk(mapping: Mapping[str, Any], prefix: str) -> None:
        for key, value in sorted(mapping.items(), key=lambda kv: str(kv[0])):
            path = f"{prefix}.{key}" if prefix else str(key)
            if isinstance(value, Mapping):
                walk(value, path)
            elif isinstance(value, (list, tuple)):
                continue
            else:
                scalar = _coerce_scalar(value)
                if scalar is not None:
                    out[path] = scalar

    walk(config, "")
    return out


def resolve_field(
    snapshot: RunSnapshot,
    field: str,
    scalars: Mapping[str, float | bool | str] | None = None,
    *,
    fallback_index: int | None = None,
) -> float | bool | str | None:
    """Resolve a `param:<path>`, `metric:<name>`, or `run:<attr>` field for one run."""
    kind, name = parse_field(field, snapshot.metrics)
    if kind == "run":
        if name == "index":
            idx = snapshot.index if snapshot.index is not None else fallback_index
            return float(idx) if idx is not None else None
        if name == "walltime":
            dt = parse_time(snapshot.info.created_at) or parse_time(snapshot.info.heartbeat_at)
            return dt.replace(tzinfo=timezone.utc).timestamp() if dt is not None else None
        return None
    if kind == "metric":
        if name in snapshot.metrics:
            val = snapshot.metrics[name]
            return float(val) if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val) else None
        if name == "_runtime":
            rt = snapshot.info.runtime_seconds()
            return float(rt) if rt is not None and math.isfinite(rt) else None
        return None
    if scalars is None:
        scalars = extract_config_scalars(snapshot.config)
    if name in scalars:
        return scalars[name]
    # Direct nested lookup fallback when a caller passes an unflattened key path.
    cur: Any = snapshot.config
    if isinstance(cur, Mapping) and name in cur and not isinstance(cur[name], (Mapping, list, tuple)):
        return _coerce_scalar(cur[name])
    for part in name.split("."):
        if isinstance(cur, Mapping) and part in cur:
            cur = cur[part]
        else:
            return None
    return _coerce_scalar(cur)


def resolve_number(
    snapshot: RunSnapshot,
    field: str,
    scalars: Mapping[str, float | bool | str] | None = None,
    *,
    fallback_index: int | None = None,
) -> float | None:
    val = resolve_field(snapshot, field, scalars, fallback_index=fallback_index)
    if isinstance(val, bool) or val is None:
        return None
    if isinstance(val, (int, float)) and math.isfinite(val):
        return float(val)
    return None


def varying_param_fields(snapshots: Sequence[RunSnapshot]) -> list[str]:
    """Prefixed `param:<path>` keys whose scalar values vary across `snapshots`, sorted."""
    seen: dict[str, set[Any]] = {}
    for snap in snapshots:
        for key, val in extract_config_scalars(snap.config).items():
            seen.setdefault(key, set()).add((type(val).__name__, val))
    return [param_field(k) for k in sorted(seen) if len(seen[k]) > 1]


def available_fields(
    snapshots: Sequence[RunSnapshot], sweep: SweepInfo | None = None
) -> tuple[list[str], list[str]]:
    """Return `(param_fields, metric_fields)`. Sweep params / varying config keys come first;
    sweep objective metric comes first in metrics."""
    sweep_params = [p.name for p in sweep.parameters] if sweep else []
    sweep_param_set = set(sweep_params)

    values_by_param: dict[str, set[Any]] = {}
    metric_keys: set[str] = set()
    for snap in snapshots:
        for k, v in extract_config_scalars(snap.config).items():
            values_by_param.setdefault(k, set()).add((type(v).__name__, v))
        metric_keys.update(snap.metrics.keys())

    varying = sorted(k for k, vals in values_by_param.items() if len(vals) > 1 and k not in sweep_param_set)
    constant = sorted(k for k, vals in values_by_param.items() if len(vals) <= 1 and k not in sweep_param_set)
    params = [param_field(k) for k in (*sweep_params, *varying, *constant)]

    ordered_metrics = sorted(metric_keys)
    if sweep and sweep.metric_name:
        if sweep.metric_name in ordered_metrics:
            ordered_metrics.remove(sweep.metric_name)
        ordered_metrics.insert(0, sweep.metric_name)
    metrics = [metric_field(m) for m in ordered_metrics]
    if "_runtime" not in metric_keys and any(s.info.runtime_seconds() is not None for s in snapshots):
        metrics.append(RUNTIME_FIELD)
    if snapshots:
        metrics.append(INDEX_FIELD)
        if any(parse_time(s.info.created_at) or parse_time(s.info.heartbeat_at) for s in snapshots):
            metrics.append(WALLTIME_FIELD)
    return params, metrics


# ---- colors & gradients --------------------------------------------------------------------


def gradient_rgb(t: float, dark: bool = True) -> tuple[int, int, int]:
    """Piecewise-linear Viridis RGB color for `t` in `[0.0, 1.0]` (0 = bad, 1 = good)."""
    stops = VIRIDIS_STOPS_DARK if dark else VIRIDIS_STOPS_LIGHT
    clamped = max(0.0, min(1.0, t))
    pos = clamped * (len(stops) - 1)
    lo = int(math.floor(pos))
    hi = min(len(stops) - 1, lo + 1)
    frac = pos - lo
    r0, g0, b0 = stops[lo]
    r1, g1, b1 = stops[hi]
    return (
        round(r0 + (r1 - r0) * frac),
        round(g0 + (g1 - g0) * frac),
        round(b0 + (b1 - b0) * frac),
    )


def gradient_hex(t: float, dark: bool = True) -> str:
    r, g, b = gradient_rgb(t, dark)
    return f"#{r:02x}{g:02x}{b:02x}"


def score_norm(value: float, lo: float, hi: float, higher_is_better: bool) -> float:
    """Map `value` onto `[0.0, 1.0]` where `0.0` is worst and `1.0` is best."""
    if not math.isfinite(lo) or not math.isfinite(hi) or hi <= lo:
        return 0.5
    raw = max(0.0, min(1.0, (value - lo) / (hi - lo)))
    return raw if higher_is_better else 1.0 - raw


def distinct_run_color(index: int, total: int, dark: bool = True) -> str:
    """Color for run `index` of `total`: fixed palette for <= 8 runs, golden-ratio HSV beyond 8."""
    if total <= MAX_SERIES:
        return series_color(index, dark)
    hue = (index * 0.6180339887498949) % 1.0
    sat = 0.72 if dark else 0.80
    val = 0.92 if dark else 0.72
    r, g, b = colorsys.hsv_to_rgb(hue, sat, val)
    return f"#{round(r * 255):02x}{round(g * 255):02x}{round(b * 255):02x}"


def fmt_tick(value: float) -> str:
    if not math.isfinite(value):
        return "—"
    if value == 0:
        return "0"
    if abs(value) >= 1e4 or abs(value) < 1e-2:
        return f"{value:.2g}"
    return f"{value:.3g}"


# ---- parallel coordinates ------------------------------------------------------------------


@dataclass(frozen=True)
class ParallelAxis:
    field: str
    label: str
    categorical: bool
    is_log: bool
    top_label: str
    bottom_label: str
    categories: tuple[str, ...] = ()
    lo: float | None = None
    hi: float | None = None


@dataclass(frozen=True)
class ParallelRun:
    run_id: str
    label: str
    score: float
    goodness: float
    color: str
    ys: tuple[float | None, ...]
    segments: tuple[tuple[Point, ...], ...]


@dataclass(frozen=True)
class ParallelCoordsData:
    axes: tuple[ParallelAxis, ...]
    runs: tuple[ParallelRun, ...]  # sorted worst -> best so best draws on top
    score_lo: float
    score_hi: float
    higher_is_better: bool
    shown_runs: int
    total_runs: int
    log_dropped: int = 0
    x_ticks: tuple[tuple[float, str], ...] = ()
    y_ticks: tuple[tuple[float, str], ...] = ()
    x_categorical: bool = False


def _split_segments(ys: Sequence[float | None]) -> tuple[tuple[Point, ...], ...]:
    segments: list[tuple[Point, ...]] = []
    current: list[Point] = []
    for k, y in enumerate(ys):
        if y is None:
            if current:
                segments.append(tuple(current))
                current = []
        else:
            current.append((float(k), y))
    if current:
        segments.append(tuple(current))
    return tuple(segments)


def compute_parallel_coords(
    snapshots: Sequence[RunSnapshot],
    axes: Sequence[str],
    log_axes: Collection[str] = (),
    higher_is_better: bool = False,
    dark: bool = True,
) -> ParallelCoordsData | None:
    """Prepare normalized parallel coordinates data. Only runs with a finite numeric value on the
    final (right-most) score axis are included; missing intermediate values break that run's line."""
    if len(axes) < 2 or not snapshots:
        return None
    log_set = set(log_axes)
    score_field = axes[-1]
    score_log = score_field in log_set
    total = len(snapshots)

    indices = _chronological_indices(snapshots)
    kept: list[tuple[RunSnapshot, Mapping[str, float | bool | str], float, int]] = []
    log_dropped = 0
    for snap, run_idx in zip(snapshots, indices):
        scalars = extract_config_scalars(snap.config)
        score = resolve_number(snap, score_field, scalars, fallback_index=run_idx)
        if score is None:
            continue
        if score_log and score <= 0:
            log_dropped += 1
            continue
        kept.append((snap, scalars, score, run_idx))

    if not kept:
        return None

    raw_columns: list[list[float | bool | str | None]] = [[] for _ in axes]
    for snap, scalars, score, run_idx in kept:
        for k, f in enumerate(axes):
            if k == len(axes) - 1:
                raw_columns[k].append(score)
            else:
                raw_columns[k].append(resolve_field(snap, f, scalars, fallback_index=run_idx))

    labels = field_labels(axes, short=True)
    axis_models: list[ParallelAxis] = []
    norm_columns: list[list[float | None]] = []

    for k, f in enumerate(axes):
        col = raw_columns[k]
        present = [v for v in col if v is not None]
        is_numeric = bool(present) and all(isinstance(v, float) and not isinstance(v, bool) for v in present)
        if is_numeric:
            is_log = f in log_set
            vals: list[float | None] = []
            for v in col:
                if v is None:
                    vals.append(None)
                elif is_log and v <= 0:  # type: ignore[operator]
                    log_dropped += 1
                    vals.append(None)
                else:
                    vals.append(float(v))  # type: ignore[arg-type]
            valid = [v for v in vals if v is not None]
            lo, hi = (min(valid), max(valid)) if valid else (0.0, 0.0)
            if is_log and valid:
                t_lo, t_hi = math.log10(lo), math.log10(hi)
                span = t_hi - t_lo
                normed = [None if v is None else (0.5 if span <= 0 else (math.log10(v) - t_lo) / span) for v in vals]
            else:
                span = hi - lo
                normed = [None if v is None else (0.5 if span <= 0 else (v - lo) / span) for v in vals]
            if f == WALLTIME_FIELD and valid:
                top_lbl = fmt_walltime_tick(hi, hi - lo)
                bot_lbl = fmt_walltime_tick(lo, hi - lo)
            else:
                top_lbl = fmt_tick(hi) if valid else "—"
                bot_lbl = fmt_tick(lo) if valid else "—"
            axis_models.append(ParallelAxis(f, labels[k], False, is_log, top_lbl, bot_lbl, lo=lo if valid else None, hi=hi if valid else None))
            norm_columns.append(normed)
        else:
            all_bool = bool(present) and all(isinstance(v, bool) for v in present)
            if all_bool:
                cats = tuple(str(b) for b in sorted({bool(v) for v in present}))
            else:
                cats = tuple(sorted({str(v) for v in present}, key=natural_key))
            pos = {c: (0.5 if len(cats) <= 1 else i / (len(cats) - 1)) for i, c in enumerate(cats)}
            normed = [None if v is None else pos[str(v)] for v in col]
            top_lbl = cats[-1] if cats else "—"
            bot_lbl = cats[0] if cats else "—"
            axis_models.append(ParallelAxis(f, labels[k], True, False, top_lbl, bot_lbl, categories=cats))
            norm_columns.append(normed)

    scores = [score for _, _, score, _ in kept]
    score_lo, score_hi = min(scores), max(scores)
    runs: list[ParallelRun] = []
    for i, (snap, _scalars, score, _run_idx) in enumerate(kept):
        ys = tuple(norm_columns[k][i] for k in range(len(axes)))
        good = score_norm(score, score_lo, score_hi, higher_is_better)
        color = gradient_hex(good, dark)
        runs.append(ParallelRun(snap.info.id, snap.info.name, score, good, color, ys, _split_segments(ys)))
    runs.sort(key=lambda r: (r.goodness, r.run_id))  # worst first, best drawn on top

    return ParallelCoordsData(
        axes=tuple(axis_models),
        runs=tuple(runs),
        score_lo=score_lo,
        score_hi=score_hi,
        higher_is_better=higher_is_better,
        shown_runs=len(runs),
        total_runs=total,
        log_dropped=log_dropped,
    )


def stagger_headers(
    labels: Sequence[str],
    axis_cols: Sequence[int],
    width: int,
    *,
    max_rows: int = MAX_HEADER_ROWS,
    min_gap: int = 2,
) -> list[str]:
    """Arrange axis names onto up to `max_rows` lines with vertical `│` guides down to each axis."""
    if not labels or not axis_cols or width <= 0:
        return []
    width = max(width, max(axis_cols) + 1)
    n = len(labels)
    placed_row: list[int] = [0] * n
    placed_span: list[tuple[int, int]] = []
    row_ranges: list[list[tuple[int, int]]] = [[] for _ in range(max_rows)]

    for i, (label, col) in enumerate(zip(labels, axis_cols)):
        clip_len = min(len(label), max(4, width // max(min(n, 2), 1)))
        text_len = min(len(label), clip_len)
        start = max(0, min(width - text_len, col - text_len // 2))
        end = start + text_len
        chosen = max_rows - 1
        for r in range(max_rows):
            if all(end + min_gap <= a or start >= b + min_gap for a, b in row_ranges[r]):
                chosen = r
                break
        placed_row[i] = chosen
        row_ranges[chosen].append((start, end))
        placed_span.append((start, end))

    used_rows = max(placed_row) + 1
    grid = [[" "] * width for _ in range(used_rows)]
    # Draw vertical guide ticks from the row just beneath each label down to the bottom row.
    for i, col in enumerate(axis_cols):
        if 0 <= col < width:
            for r in range(placed_row[i] + 1, used_rows):
                grid[r][col] = "│"
    # Draw label text on top of guides.
    for i, label in enumerate(labels):
        start, end = placed_span[i]
        text = label if len(label) <= end - start else label[: max(1, end - start - 1)] + "…"
        r = placed_row[i]
        for offset, ch in enumerate(text):
            pos = start + offset
            if 0 <= pos < width:
                grid[r][pos] = ch
    return ["".join(row) for row in grid]


# ---- scatter plot --------------------------------------------------------------------------


@dataclass(frozen=True)
class LinearFit:
    slope: float
    intercept: float
    r_squared: float
    line: tuple[Point, ...]  # points in data coordinates for plotting


@dataclass(frozen=True)
class ScatterPoint:
    x: float
    y: float
    color: str
    run_id: str
    label: str
    color_value: float | None = None
    goodness: float = 0.5


@dataclass(frozen=True)
class ScatterData:
    points: tuple[ScatterPoint, ...]
    regression: LinearFit | None
    pareto_line: tuple[Point, ...]
    pareto_mode: str
    color_mode: str
    color_lo: float | None
    color_hi: float | None
    higher_is_better: bool
    shown_runs: int
    total_runs: int
    log_dropped: int = 0
    x_ticks: tuple[tuple[float, str], ...] = ()
    y_ticks: tuple[tuple[float, str], ...] = ()
    x_categorical: bool = False


def fit_linear_regression(
    points: Sequence[Point], *, logx: bool = False, logy: bool = False, samples: int = 40
) -> LinearFit | None:
    """Ordinary least squares linear fit in plotted coordinates (`log10` when log axis is on)."""
    if len(points) < 2:
        return None
    tx = [math.log10(x) if logx else x for x, _ in points]
    ty = [math.log10(y) if logy else y for _, y in points]
    n = len(tx)
    mean_x = sum(tx) / n
    mean_y = sum(ty) / n
    sxx = sum((x - mean_x) ** 2 for x in tx)
    if sxx <= 1e-18:
        return None
    sxy = sum((x - mean_x) * (y - mean_y) for x, y in zip(tx, ty))
    slope = sxy / sxx
    intercept = mean_y - slope * mean_x
    ss_res = sum((y - (slope * x + intercept)) ** 2 for x, y in zip(tx, ty))
    ss_tot = sum((y - mean_y) ** 2 for y in ty)
    if ss_tot <= 1e-18:
        r2 = 1.0 if ss_res <= 1e-18 else 0.0
    else:
        r2 = max(0.0, min(1.0, 1.0 - ss_res / ss_tot))

    lo_x, hi_x = min(tx), max(tx)
    steps = max(2, samples) if (logx or logy) else 2
    line: list[Point] = []
    for i in range(steps):
        u = lo_x + (hi_x - lo_x) * (i / (steps - 1))
        v = slope * u + intercept
        line.append((10.0**u if logx else u, 10.0**v if logy else v))
    return LinearFit(slope, intercept, r2, tuple(line))


def compute_pareto_envelope(
    points: Sequence[Point], mode: str, *, logx: bool = False, logy: bool = False
) -> tuple[Point, ...]:
    """Monotonic running `max` (non-decreasing) or `min` (non-increasing) staircase across X.
    At every x along the plot, shows the best value seen so far (never goes back down/up)."""
    if mode not in ("max", "min") or not points:
        return ()
    by_x: dict[float, float] = {}
    for x, y in points:
        tx = math.log10(x) if logx else x
        ty = math.log10(y) if logy else y
        if tx not in by_x:
            by_x[tx] = ty
        else:
            by_x[tx] = max(by_x[tx], ty) if mode == "max" else min(by_x[tx], ty)
    ordered = sorted(by_x.items(), key=lambda p: p[0])
    first_x, best = ordered[0]
    steps: list[Point] = [(first_x, best)]
    for tx, ty in ordered[1:]:
        improved = (mode == "max" and ty > best) or (mode == "min" and ty < best)
        if improved:
            steps.append((tx, best))
            steps.append((tx, ty))
            best = ty
    last_x = ordered[-1][0]
    if last_x > steps[-1][0]:
        steps.append((last_x, best))
    return tuple((10.0**tx if logx else tx, 10.0**ty if logy else ty) for tx, ty in steps)


def compute_scatter(
    snapshots: Sequence[RunSnapshot],
    x_field: str,
    y_field: str,
    opts: ChartOptions = ChartOptions(),
    *,
    color_mode: str = "single",
    color_by: str = "",
    higher_is_better: bool = False,
    regression: bool = False,
    pareto: str = "off",
    dark: bool = True,
) -> ScatterData | None:
    """Prepare scatter points, optional linear regression fit, and optional Pareto convex-hull line."""
    total = len(snapshots)
    indices = _chronological_indices(snapshots)
    scalars_list = [extract_config_scalars(s.config) for s in snapshots]

    # Support categorical/boolean X-axis when logx is off.
    raw_xs = [
        resolve_field(snap, x_field, scalars, fallback_index=run_idx)
        for snap, scalars, run_idx in zip(snapshots, scalars_list, indices)
    ]
    present_xs = [v for v in raw_xs if v is not None]
    x_categorical = (
        not opts.logx
        and bool(present_xs)
        and not all(isinstance(v, float) and not isinstance(v, bool) for v in present_xs)
    )
    x_ticks: tuple[tuple[float, str], ...] = ()
    cat_map: dict[str, float] = {}
    if x_categorical:
        all_bool = all(isinstance(v, bool) for v in present_xs)
        if all_bool:
            cats = tuple(str(b) for b in sorted({bool(v) for v in present_xs}))
        else:
            cats = tuple(sorted({str(v) for v in present_xs}, key=natural_key))
        cat_map = {c: float(i) for i, c in enumerate(cats)}
        x_ticks = tuple((float(i), c) for i, c in enumerate(cats))

    raw: list[tuple[int, RunSnapshot, float, float, float | None]] = []
    log_dropped = 0
    for idx, (snap, scalars, run_idx, x_raw) in enumerate(zip(snapshots, scalars_list, indices, raw_xs)):
        if x_categorical:
            x = None if x_raw is None else cat_map[str(x_raw)]
        else:
            x = resolve_number(snap, x_field, scalars, fallback_index=run_idx)
        y = resolve_number(snap, y_field, scalars, fallback_index=run_idx)
        if x is None or y is None:
            continue
        cval = resolve_number(snap, color_by, scalars, fallback_index=run_idx) if color_mode == "metric" and color_by else None
        if color_mode == "metric" and color_by and cval is None:
            continue
        if (opts.logx and x <= 0) or (opts.logy and y <= 0):
            log_dropped += 1
            continue
        raw.append((idx, snap, x, y, cval))

    if not raw:
        return None

    if not x_categorical and x_field == WALLTIME_FIELD and not opts.logx:
        x_ticks = _walltime_ticks([x for _, _, x, _, _ in raw])
    y_ticks = _walltime_ticks([y for _, _, _, y, _ in raw]) if (y_field == WALLTIME_FIELD and not opts.logy) else ()

    color_lo: float | None = None
    color_hi: float | None = None
    if color_mode == "metric" and color_by:
        cvals = [c for _, _, _, _, c in raw if c is not None]
        color_lo, color_hi = min(cvals), max(cvals)

    points: list[ScatterPoint] = []
    single_color = series_color(0, dark)
    for idx, snap, x, y, cval in raw:
        if color_mode == "run":
            color = distinct_run_color(idx, max(total, 1), dark)
            good = 0.5
        elif color_mode == "metric" and color_lo is not None and color_hi is not None and cval is not None:
            good = score_norm(cval, color_lo, color_hi, higher_is_better)
            color = gradient_hex(good, dark)
        else:
            color = single_color
            good = 0.5
        points.append(ScatterPoint(x, y, color, snap.info.id, snap.info.name, cval, good))

    if color_mode == "metric":
        points.sort(key=lambda p: (p.goodness, p.run_id))  # worst first, best on top

    xy = [(p.x, p.y) for p in points]
    fit = fit_linear_regression(xy, logx=opts.logx, logy=opts.logy) if regression else None
    env = compute_pareto_envelope(xy, pareto, logx=opts.logx, logy=opts.logy) if pareto in ("max", "min") else ()
    return ScatterData(
        points=tuple(points),
        regression=fit,
        pareto_line=env,
        pareto_mode=pareto if pareto in ("max", "min") else "off",
        color_mode=color_mode,
        color_lo=color_lo,
        color_hi=color_hi,
        higher_is_better=higher_is_better,
        shown_runs=len(points),
        total_runs=total,
        log_dropped=log_dropped,
        x_ticks=x_ticks,
        y_ticks=y_ticks,
        x_categorical=x_categorical,
    )


# ---- PCA (pure Python, symmetric Jacobi eigendecomposition) --------------------------------


@dataclass(frozen=True)
class PCAPoint:
    pc1: float
    pc2: float
    objective: float
    goodness: float
    color: str
    run_id: str
    label: str


@dataclass(frozen=True)
class PCAData:
    points: tuple[PCAPoint, ...]  # sorted worst -> best
    explained_pct: tuple[float, float]
    objective_lo: float
    objective_hi: float
    higher_is_better: bool
    standardized: bool
    n_features: int
    shown_runs: int
    total_runs: int


def jacobi_eigen_symmetric(matrix: Sequence[Sequence[float]], tol: float = 1e-11) -> tuple[list[float], list[list[float]]]:
    """Eigenvalues and eigenvectors of a small real symmetric matrix via cyclic Jacobi rotations.
    Returns `(eigenvalues_desc, eigenvectors_as_columns_desc)`."""
    n = len(matrix)
    if n == 0:
        return [], []
    a = [[float(matrix[i][j]) for j in range(n)] for i in range(n)]
    v = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    max_sweeps = max(50, 20 * n * n)

    for _ in range(max_sweeps):
        # Find largest off-diagonal element.
        p, q, max_off = 0, 1 if n > 1 else 0, 0.0
        for i in range(n):
            row = a[i]
            for j in range(i + 1, n):
                val = abs(row[j])
                if val > max_off:
                    max_off, p, q = val, i, j
        if max_off <= tol:
            break
        app, aqq, apq = a[p][p], a[q][q], a[p][q]
        if abs(apq) <= tol:
            break
        tau = (aqq - app) / (2.0 * apq)
        t = math.copysign(1.0 / (abs(tau) + math.sqrt(1.0 + tau * tau)), tau) if tau != 0 else 1.0
        c = 1.0 / math.sqrt(1.0 + t * t)
        s = t * c
        a[p][p] = app - t * apq
        a[q][q] = aqq + t * apq
        a[p][q] = a[q][p] = 0.0
        for r in range(n):
            if r != p and r != q:
                arp, arq = a[r][p], a[r][q]
                a[r][p] = a[p][r] = c * arp - s * arq
                a[r][q] = a[q][r] = s * arp + c * arq
        for r in range(n):
            vrp, vrq = v[r][p], v[r][q]
            v[r][p] = c * vrp - s * vrq
            v[r][q] = s * vrp + c * vrq

    order = sorted(range(n), key=lambda i: a[i][i], reverse=True)
    evals = [a[i][i] for i in order]
    evecs = [[v[r][i] for i in order] for r in range(n)]
    return evals, evecs


def _canonicalize_sign(vec: list[float]) -> list[float]:
    if not vec:
        return vec
    idx = max(range(len(vec)), key=lambda i: abs(vec[i]))
    if vec[idx] < 0:
        return [-x for x in vec]
    return vec


def compute_pca(
    snapshots: Sequence[RunSnapshot],
    param_fields: Sequence[str],
    objective_field: str,
    *,
    higher_is_better: bool = False,
    standardize: bool = True,
    dark: bool = True,
) -> PCAData | None:
    """Compute 2D PCA over checked parameters (numeric, bool, one-hot categorical) for runs that
    have every checked parameter and a finite numeric objective value."""
    if len(param_fields) < 2 or not objective_field or not snapshots:
        return None
    total = len(snapshots)
    kept: list[tuple[RunSnapshot, list[float | bool | str], float]] = []
    for snap in snapshots:
        scalars = extract_config_scalars(snap.config)
        obj = resolve_number(snap, objective_field, scalars)
        if obj is None:
            continue
        vals = [resolve_field(snap, f, scalars) for f in param_fields]
        if any(v is None for v in vals):
            continue
        kept.append((snap, vals, obj))  # type: ignore[arg-type]

    if len(kept) < 2:
        return None

    # Encode feature matrix X (N x D).
    n = len(kept)
    cols: list[list[float]] = []
    for k in range(len(param_fields)):
        col_vals = [vals[k] for _, vals, _ in kept]
        if all(isinstance(v, bool) for v in col_vals):
            cols.append([1.0 if v else 0.0 for v in col_vals])
        elif all(isinstance(v, float) and not isinstance(v, bool) for v in col_vals):
            cols.append([float(v) for v in col_vals])  # type: ignore[arg-type]
        else:
            cats = sorted({str(v) for v in col_vals}, key=natural_key)
            if len(cats) == 1:
                cols.append([0.0] * n)
            else:
                for cat in cats:
                    cols.append([1.0 if str(v) == cat else 0.0 for v in col_vals])

    d = len(cols)
    # Center and optionally z-score standardize each column.
    x_cols: list[list[float]] = []
    for col in cols:
        mean = sum(col) / n
        centered = [v - mean for v in col]
        if standardize:
            var = sum(v * v for v in centered) / n
            std = math.sqrt(var)
            x_cols.append([v / std for v in centered] if std > 1e-12 else [0.0] * n)
        else:
            x_cols.append(centered)

    x_rows = [[x_cols[j][i] for j in range(d)] for i in range(n)]
    denom = float(max(n - 1, 1))

    if d <= n:
        cov = [[sum(x_rows[i][a] * x_rows[i][b] for i in range(n)) / denom for b in range(d)] for a in range(d)]
        evals, evecs = jacobi_eigen_symmetric(cov)
        pos_evals = [max(0.0, e) for e in evals]
        total_var = sum(pos_evals)
        pc_scores: list[list[float]] = [[0.0] * n, [0.0] * n]
        explained = [0.0, 0.0]
        if total_var > 1e-18:
            for comp in range(min(2, d)):
                vec = _canonicalize_sign([evecs[j][comp] for j in range(d)])
                pc_scores[comp] = [sum(x_rows[i][j] * vec[j] for j in range(d)) for i in range(n)]
                explained[comp] = (pos_evals[comp] / total_var) * 100.0
    else:
        # Dual Gram matrix G = (1/(n-1)) X X^T avoids huge D x D decomposition on one-hot configs.
        gram = [[sum(x_rows[i][j] * x_rows[k][j] for j in range(d)) / denom for k in range(n)] for i in range(n)]
        evals, evecs = jacobi_eigen_symmetric(gram)
        pos_evals = [max(0.0, e) for e in evals]
        total_var = sum(pos_evals)
        pc_scores = [[0.0] * n, [0.0] * n]
        explained = [0.0, 0.0]
        if total_var > 1e-18:
            for comp in range(min(2, n)):
                lam = pos_evals[comp]
                if lam <= 1e-18:
                    continue
                u = [evecs[i][comp] for i in range(n)]
                # Recover feature loading direction v = X^T u / sqrt(denom * lam) for canonical sign.
                scale = math.sqrt(denom * lam)
                loading = [sum(x_rows[i][j] * u[i] for i in range(n)) / scale for j in range(d)]
                idx = max(range(d), key=lambda j: abs(loading[j]))
                sign = -1.0 if loading[idx] < 0 else 1.0
                pc_scores[comp] = [sign * u[i] * scale for i in range(n)]
                explained[comp] = (lam / total_var) * 100.0

    objs = [obj for _, _, obj in kept]
    obj_lo, obj_hi = min(objs), max(objs)
    points: list[PCAPoint] = []
    for i, (snap, _vals, obj) in enumerate(kept):
        good = score_norm(obj, obj_lo, obj_hi, higher_is_better)
        color = gradient_hex(good, dark)
        points.append(PCAPoint(pc_scores[0][i], pc_scores[1][i], obj, good, color, snap.info.id, snap.info.name))
    points.sort(key=lambda p: (p.goodness, p.run_id))  # worst first, best on top

    return PCAData(
        points=tuple(points),
        explained_pct=(explained[0], explained[1]),
        objective_lo=obj_lo,
        objective_hi=obj_hi,
        higher_is_better=higher_is_better,
        standardized=standardize,
        n_features=d,
        shown_runs=n,
        total_runs=total,
    )
