"""W&B sweep parsing, best-run calculation, and default plot layout generation. UI-free."""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

from .api.models import RunInfo, RunSnapshot, SweepInfo, SweepParam
from .charts import PARALLEL, PCA, SCATTER, ChartOptions, ChartSpec, Panel

SWEEP_PANEL = "Sweep"
SCATTER_PANEL = "Scatter"
METRIC_PREFIX = "metric:"
PARAM_PREFIX = "param:"
SWEEP_STATE_TRANSITIONS: dict[str, frozenset[str]] = {
    "PAUSED": frozenset({"RUNNING", "PAUSED"}),
    "RUNNING": frozenset({"PAUSED", "RUNNING"}),
    "CANCELED": frozenset({"RUNNING", "PAUSED", "PENDING", "CANCELED"}),
}
MAX_AUTO_CROSS_PARAMS = 6


def parse_sweep_float(value: Any) -> float | None:
    """Parse a finite float from a number or numeric string (e.g. '1e-05')."""
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        out = float(value)
        return out if math.isfinite(out) else None
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        try:
            out = float(text)
        except ValueError:
            return None
        return out if math.isfinite(out) else None
    return None


def _parse_config_yaml(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return dict(raw)
    if not isinstance(raw, str) or not raw.strip():
        return {}
    try:
        import yaml

        loaded = yaml.safe_load(raw)
        return dict(loaded) if isinstance(loaded, dict) else {}
    except Exception:
        return {}


def extract_sweep_params(raw_params: Any, prefix: str = "") -> tuple[SweepParam, ...]:
    """Flatten W&B sweep `parameters` (including nested `parameters` blocks and shorthand values)."""
    if not isinstance(raw_params, Mapping):
        return ()
    out: list[SweepParam] = []
    for key, spec in sorted(raw_params.items(), key=lambda kv: str(kv[0])):
        path = f"{prefix}.{key}" if prefix else str(key)
        if not isinstance(spec, Mapping):
            out.append(SweepParam(path, values=(spec,)))
            continue
        has_leaf_keys = any(k in spec for k in ("values", "value", "distribution", "min", "max"))
        nested = spec.get("parameters")
        if isinstance(nested, Mapping) and not has_leaf_keys:
            out.extend(extract_sweep_params(nested, path))
            continue
        values: tuple[Any, ...] = ()
        if isinstance(spec.get("values"), list):
            values = tuple(spec["values"])
        elif "value" in spec:
            values = (spec["value"],)
        out.append(
            SweepParam(
                name=path,
                distribution=str(spec.get("distribution") or ""),
                min=parse_sweep_float(spec.get("min")),
                max=parse_sweep_float(spec.get("max")),
                values=values,
            )
        )
    return tuple(out)


def parse_sweep_node(node: Mapping[str, Any]) -> SweepInfo:
    """Convert a GraphQL Sweep fragment node into a `SweepInfo`."""
    cfg = _parse_config_yaml(node.get("config"))
    sweep_id = str(node.get("name") or node.get("id") or "")
    storage_id = str(node.get("id") or "")
    display = node.get("displayName")
    cfg_name = cfg.get("name")
    name = str(display or cfg_name or sweep_id)
    state = str(node.get("state") or "").upper()
    method = str(node.get("method") or cfg.get("method") or "").lower()

    metric_cfg = cfg.get("metric") if isinstance(cfg.get("metric"), Mapping) else {}
    metric_name = str(metric_cfg.get("name") or "")
    raw_goal = str(metric_cfg.get("goal") or "minimize").strip().lower()
    metric_goal = "maximize" if raw_goal.startswith("max") else "minimize"

    params = extract_sweep_params(cfg.get("parameters"))
    run_count = node.get("runCount")
    expected = node.get("runCountExpected")
    return SweepInfo(
        id=sweep_id,
        name=name,
        state=state,
        method=method,
        metric_name=metric_name,
        metric_goal=metric_goal,
        parameters=params,
        run_count=run_count if isinstance(run_count, int) and not isinstance(run_count, bool) else None,
        expected_run_count=expected if isinstance(expected, int) and not isinstance(expected, bool) else None,
        created_at=str(node.get("createdAt") or ""),
        updated_at=str(node.get("updatedAt") or ""),
        description=str(node.get("description") or ""),
        storage_id=storage_id,
        config=cfg,
    )


def validate_sweep_state_transition(current: str, target: str) -> str:
    """Validate transitioning a sweep from `current` to `target` and return the uppercase target."""
    curr = current.strip().upper()
    tgt = target.strip().upper()
    allowed = SWEEP_STATE_TRANSITIONS.get(tgt)
    if allowed is None:
        raise ValueError(f"Unsupported sweep state: {target!r}")
    if curr and curr not in allowed:
        raise ValueError(f"Cannot set a {curr.lower()} sweep to {tgt.lower()}.")
    return tgt


def best_sweep_run(
    snapshots: Sequence[RunSnapshot], metric_name: str, higher_is_better: bool
) -> tuple[RunInfo, float] | None:
    """Compute the true best `(RunInfo, value)` honoring `higher_is_better`.
    Never relies on W&B's GraphQL `bestLoss`, which reports the minimum even on maximize sweeps."""
    if not metric_name:
        return None
    candidates: list[tuple[float, RunInfo]] = []
    for snap in snapshots:
        val = snap.metrics.get(metric_name)
        if val is not None and isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val):
            candidates.append((float(val), snap.info))
    if not candidates:
        return None
    val, info = (max if higher_is_better else min)(candidates, key=lambda pair: pair[0])
    return info, val


def build_sweep_panels(sweep: SweepInfo, snapshots: Sequence[RunSnapshot]) -> list[Panel]:
    """Build the default panels for a sweep:
    - Sweep panel (3 plots): Parallel Coordinates (objective on right-most axis), PCA of parameters
      (colored by objective), and Objective vs. submission Index scatter with Pareto line (min/max
      matching the sweep Goal).
    - Scatter panel: one Scatter plot per optimized parameter (Objective vs. parameter) with a
      fitted OLS line, colored by the objective."""
    from .crossplots import INDEX_FIELD, RUN_PREFIX, available_fields, metric_field, param_field, varying_param_fields

    if sweep.parameters:
        param_defs = list(sweep.parameters)
        param_names = [p.name for p in param_defs]
        log_axes = tuple(param_field(p.name) for p in param_defs if p.is_log)
    else:
        varying = varying_param_fields(snapshots)[:MAX_AUTO_CROSS_PARAMS]
        param_names = [f.removeprefix(PARAM_PREFIX) for f in varying]
        param_defs = []
        log_axes = ()

    objective = sweep.metric_name
    if not objective:
        _, metric_fields = available_fields(snapshots, sweep)
        candidates = [
            m for m in metric_fields
            if not m.startswith(RUN_PREFIX) and m != f"{METRIC_PREFIX}_runtime"
        ]
        if candidates:
            objective = candidates[0].removeprefix(METRIC_PREFIX)

    if not objective:
        return []

    obj_field = metric_field(objective)
    p_fields = [param_field(p) for p in param_names]
    higher = sweep.higher_is_better
    pareto_mode = "max" if higher else "min"

    sweep_charts: list[ChartSpec] = []
    if p_fields:
        sweep_charts.append(
            ChartSpec(
                y=obj_field,
                kind=PARALLEL,
                more=tuple(p_fields),
                higher_is_better=higher,
                log_axes=log_axes,
            )
        )
    if len(p_fields) >= 2:
        sweep_charts.append(
            ChartSpec(
                y=obj_field,
                kind=PCA,
                more=tuple(p_fields),
                higher_is_better=higher,
                standardize=True,
            )
        )
    sweep_charts.append(
        ChartSpec(
            y=obj_field,
            x=INDEX_FIELD,
            kind=SCATTER,
            higher_is_better=higher,
            color_mode="metric",
            color_by=obj_field,
            pareto=pareto_mode,
        )
    )

    scatter_charts: list[ChartSpec] = []
    if param_defs:
        for p in param_defs:
            scatter_charts.append(
                ChartSpec(
                    y=obj_field,
                    x=param_field(p.name),
                    kind=SCATTER,
                    opts=ChartOptions(logx=p.is_log),
                    higher_is_better=higher,
                    color_mode="metric",
                    color_by=obj_field,
                    regression=True,
                )
            )
    else:
        for pf in p_fields:
            scatter_charts.append(
                ChartSpec(
                    y=obj_field,
                    x=pf,
                    kind=SCATTER,
                    higher_is_better=higher,
                    color_mode="metric",
                    color_by=obj_field,
                    regression=True,
                )
            )

    panels = [Panel(SWEEP_PANEL, sweep_charts)]
    if scatter_charts:
        panels.append(Panel(SCATTER_PANEL, scatter_charts))
    return panels
