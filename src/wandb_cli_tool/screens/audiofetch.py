"""Getting one logged audio clip onto disk and reading its waveform. Runs in a worker thread."""

from __future__ import annotations

import threading
from collections import OrderedDict
from pathlib import Path
from typing import TYPE_CHECKING, Callable

from ..api import FileInfo, RunRef
from ..audio import Waveform, read_waveform
from ..images import ImageStep
from ..media import MAX_AUDIO_BYTES
from .files import DOWNLOAD_CACHE_BYTES, DOWNLOAD_NAMESPACE, download_dir
from .imagefetch import Superseded

if TYPE_CHECKING:
    from ..app import WandbCliApp

WAVEFORM_CACHE_SIZE = 256  # a waveform is a few KB


def fetch_audio(
    app: "WandbCliApp", ref: RunRef, step: ImageStep, sub: int, wanted: Callable[[], bool] = lambda: True
) -> tuple[Path, Waveform | None, str]:
    """`(file, waveform, note)` for `step[sub]`. The waveform is None, with a note saying why, when the
    clip can be played but not drawn. Raises if it is too large or cannot be downloaded, and
    `Superseded` if `wanted()` turned false before the download."""
    path = step.paths[sub]
    size = step.size(sub)
    if size is not None and size > MAX_AUDIO_BYTES:
        raise ValueError(f"The audio is too large to load ({size // 1024 // 1024} MB).")
    folder = download_dir(app.cache.root, ref, FileInfo(path, size, step.identity(sub)))
    target = folder / path
    if not (target.is_file() and (size is None or target.stat().st_size == size)):
        if not wanted():
            raise Superseded()
        app.cache.prune_dir_sometimes(DOWNLOAD_NAMESPACE, DOWNLOAD_CACHE_BYTES)
        app.client.download_file(ref, path, folder)
    try:
        return target, WAVEFORMS.read(target), ""
    except ValueError as exc:
        return target, None, str(exc)


class WaveformCache:
    """Waveforms already read, by file and file version, so going back to a clip does not decode it again
    (or run ffmpeg again). Thread-safe."""

    def __init__(self, size: int = WAVEFORM_CACHE_SIZE) -> None:
        self.size = size
        self._waves: OrderedDict[tuple, Waveform] = OrderedDict()
        self._lock = threading.Lock()

    def read(self, path: Path) -> Waveform:
        stat = path.stat()
        key = (str(path), stat.st_mtime_ns, stat.st_size)
        with self._lock:
            wave = self._waves.get(key)
            if wave is not None:
                self._waves.move_to_end(key)
                return wave
        wave = read_waveform(path)
        with self._lock:
            self._waves[key] = wave
            while len(self._waves) > self.size:
                self._waves.popitem(last=False)
        return wave


WAVEFORMS = WaveformCache()
