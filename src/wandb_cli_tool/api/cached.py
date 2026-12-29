"""Transparent caching of slow, immutable run data in front of any WandbClient."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Any, Callable, Iterator, Sequence

from ..series import Point
from ..audio import AudioInfo
from ..images import ImageInfo, ImageSeries, ImageStep
from ..tables import TableData, TableInfo
from .cache import DiskCache
from .client import WandbClient
from .copy_run import CopyJob
from .models import CopyEstimate, FileInfo, ProjectInfo, RunInfo, RunMetadata, RunRef, RunSnapshot, SweepInfo

NAMESPACE = "run"


class CachedClient:
    """Caches chart data (metric keys, series, system rows) of *finished* runs.

    Runs without a `version` (still running, or state unknown) always go to W&B.
    Everything else is passed straight through; logs are streamed and not cached.
    """

    def __init__(self, inner: WandbClient, cache: DiskCache) -> None:
        self._inner = inner
        self._cache = cache

    def list_entities(self) -> list[str]:
        return self._inner.list_entities()

    def iter_projects(self, entity: str) -> Iterator[ProjectInfo]:
        return self._inner.iter_projects(entity)

    def iter_runs(self, entity: str, project: str) -> Iterator[RunInfo]:
        return self._inner.iter_runs(entity, project)

    def iter_sweeps(self, entity: str, project: str) -> Iterator[SweepInfo]:
        return self._inner.iter_sweeps(entity, project)

    def sweep_details(self, entity: str, project: str, sweep_id: str) -> SweepInfo:
        return self._inner.sweep_details(entity, project, sweep_id)

    def iter_run_snapshots(
        self, entity: str, project: str, *, sweep_id: str | None = None, run_ids: Sequence[str] | None = None
    ) -> Iterator[RunSnapshot]:
        for snap in self._inner.iter_run_snapshots(entity, project, sweep_id=sweep_id, run_ids=run_ids):
            if snap.info.version is not None:
                ref = RunRef(entity, project, snap.info.id, snap.info.version)
                self._cache.set(NAMESPACE, f"{ref.path}@{ref.version}:config", snap.config)
                self._cache.set(NAMESPACE, f"{ref.path}@{ref.version}:keys", sorted(snap.metrics))
                self._cache.set(NAMESPACE, f"{ref.path}@{ref.version}:values", snap.metrics)
            yield snap

    def sweep_url(self, entity: str, project: str, sweep_id: str) -> str:
        return self._inner.sweep_url(entity, project, sweep_id)

    def set_sweep_state(self, entity: str, project: str, sweep_id: str, state: str) -> str:
        return self._inner.set_sweep_state(entity, project, sweep_id, state)

    def console_lines(self, ref: RunRef) -> Iterator[str]:
        return self._inner.console_lines(ref)

    # Not cached: tags/group change without the run changing, files are listed live.
    def run_details(self, ref: RunRef) -> RunInfo:
        return self._inner.run_details(ref)

    def iter_files(self, ref: RunRef) -> Iterator[FileInfo]:
        return self._inner.iter_files(ref)

    def download_file(self, ref: RunRef, name: str, dest: Path) -> Path:
        return self._inner.download_file(ref, name, dest)

    def set_group(self, ref: RunRef, group: str) -> None:
        self._inner.set_group(ref, group)

    def add_tags(self, ref: RunRef, tags: list[str]) -> list[str]:
        return self._inner.add_tags(ref, tags)

    def rename_run(self, ref: RunRef, name: str) -> str:
        return self._inner.rename_run(ref, name)

    def set_notes(self, ref: RunRef, notes: str) -> str:
        return self._inner.set_notes(ref, notes)

    def copy_estimate(self, ref: RunRef) -> CopyEstimate:
        return self._inner.copy_estimate(ref)

    def start_copy(self, ref: RunRef) -> CopyJob:
        return self._inner.start_copy(ref)

    def run_url(self, ref: RunRef) -> str:
        return self._inner.run_url(ref)

    def stop_run(self, ref: RunRef) -> None:
        self._inner.stop_run(ref)

    def delete_run(self, ref: RunRef, delete_artifacts: bool = False) -> None:
        self._inner.delete_run(ref, delete_artifacts)

    def run_metadata(self, ref: RunRef) -> RunMetadata:
        data = self._memo(ref, "metadata", lambda: asdict(self._inner.run_metadata(ref)))
        return RunMetadata(**data)

    def run_config(self, ref: RunRef) -> dict[str, Any]:
        return self._memo(ref, "config", lambda: self._inner.run_config(ref))

    def _memo(self, ref: RunRef, name: str, fetch: Callable[[], Any]) -> Any:
        if ref.version is None:
            return fetch()
        key = f"{ref.path}@{ref.version}:{name}"
        hit = self._cache.get(NAMESPACE, key)
        if hit is not None:
            return hit
        value = fetch()
        self._cache.set(NAMESPACE, key, value)
        return value

    def metric_keys(self, ref: RunRef) -> list[str]:
        return self._memo(ref, "keys", lambda: self._inner.metric_keys(ref))

    def metric_series(self, ref: RunRef, y: str, x: str) -> list[Point]:
        rows = self._memo(
            ref, f"series:{x}:{y}", lambda: self._inner.metric_series(ref, y, x)
        )
        return [(p[0], p[1]) for p in rows]  # JSON turns tuples into lists

    def metric_series_many(self, ref: RunRef, names: list[str], x: str) -> dict[str, list[Point]]:
        """Whatever is already cached is used; only the missing metrics are requested (in one request)."""
        names = list(dict.fromkeys(names))
        out: dict[str, list[Point]] = {}
        missing = []
        for name in names:
            hit = None if ref.version is None else self._cache.get(NAMESPACE, f"{ref.path}@{ref.version}:series:{x}:{name}")
            if hit is None:
                missing.append(name)
            else:
                out[name] = [(p[0], p[1]) for p in hit]
        if missing:
            fetched = self._inner.metric_series_many(ref, missing, x)
            for name, points in fetched.items():
                out[name] = points
                if ref.version is not None:
                    self._cache.set(NAMESPACE, f"{ref.path}@{ref.version}:series:{x}:{name}", points)
        return {n: out[n] for n in names if n in out}

    def metric_values(self, ref: RunRef) -> dict[str, float]:
        return self._memo(ref, "values", lambda: self._inner.metric_values(ref))

    def run_tables(self, ref: RunRef) -> list[TableInfo]:
        data = self._memo(ref, "tables", lambda: [asdict(t) for t in self._inner.run_tables(ref)])
        return [TableInfo(**d) for d in data]

    def run_images(self, ref: RunRef) -> list[ImageInfo]:
        data = self._memo(ref, "images", lambda: [asdict(i) for i in self._inner.run_images(ref)])
        return [ImageInfo(**d) for d in data]

    def run_audios(self, ref: RunRef) -> list[AudioInfo]:
        data = self._memo(ref, "audios", lambda: [asdict(i) for i in self._inner.run_audios(ref)])
        return [AudioInfo(**d) for d in data]

    def image_steps(self, ref: RunRef, key: str) -> ImageSeries:
        return self._steps(ref, f"imgsteps:{key}", lambda: self._inner.image_steps(ref, key))

    def audio_steps(self, ref: RunRef, key: str) -> ImageSeries:
        return self._steps(ref, f"audiosteps:{key}", lambda: self._inner.audio_steps(ref, key))

    def _steps(self, ref: RunRef, name: str, load) -> ImageSeries:
        def fetch():
            series = load()
            return {"steps": [asdict(s) for s in series.steps], "total": series.total}

        d = self._memo(ref, name, fetch)
        steps = tuple(
            ImageStep(s["step"], tuple(s["paths"]), tuple(s["sha256s"]), tuple(s["sizes"]), tuple(s["captions"]))
            for s in d["steps"]
        )
        return ImageSeries(steps, d["total"])

    def table_data(self, ref: RunRef, path: str) -> TableData:
        d = self._memo(ref, f"table:{path}", lambda: asdict(self._inner.table_data(ref, path)))
        return TableData(tuple(d["columns"]), tuple(tuple(r) for r in d["rows"]), d["total_rows"], d["total_cols"])

    def system_rows(self, ref: RunRef) -> list[dict[str, Any]]:
        return self._memo(ref, "system", lambda: self._inner.system_rows(ref))
