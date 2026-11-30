"""Getting one logged image onto disk, ready to show: download (cached by content), a screen-sized copy,
and a frame scaled (and sixel-encoded) for the widget that draws it. Runs in a worker thread, so the UI
thread only swaps the finished frame in."""

from __future__ import annotations

import threading
from collections import OrderedDict
from pathlib import Path
from typing import TYPE_CHECKING, Callable

from ..api import FileInfo, RunRef
from ..images import IMAGE_ERRORS, THUMBNAIL_SIDE, ImageStep, make_thumbnail
from ..imageview import Frame, FrameRequest, prepare_frame
from ..media import MAX_IMAGE_BYTES
from .files import DOWNLOAD_CACHE_BYTES, DOWNLOAD_NAMESPACE, download_dir

if TYPE_CHECKING:
    from ..app import WandbCliApp

FRAME_CACHE_SIZE = 48  # frames kept in memory, so going back to a step shows it at once


class Superseded(Exception):
    """The image or clip is no longer wanted (the slider moved on): the work was dropped part-way."""


class FrameCache:
    """The most recently prepared frames, by file, file version and request. Thread-safe."""

    def __init__(self, size: int = FRAME_CACHE_SIZE) -> None:
        self.size = size
        self._frames: OrderedDict[tuple, Frame] = OrderedDict()
        self._lock = threading.Lock()

    @staticmethod
    def key(path: Path, request: FrameRequest) -> tuple:
        stat = path.stat()
        return (str(path), stat.st_mtime_ns, stat.st_size, request)

    def get(self, key: tuple) -> Frame | None:
        with self._lock:
            frame = self._frames.get(key)
            if frame is not None:
                self._frames.move_to_end(key)
            return frame

    def put(self, key: tuple, frame: Frame) -> None:
        with self._lock:
            self._frames[key] = frame
            self._frames.move_to_end(key)
            while len(self._frames) > self.size:
                self._frames.popitem(last=False)


FRAMES = FrameCache()


def fetch_image(
    app: "WandbCliApp", ref: RunRef, step: ImageStep, sub: int, wanted: Callable[[], bool] = lambda: True
) -> tuple[Path, Path]:
    """Return `(thumbnail_path, original_path)` for `step[sub]`. Raises if too large, impossible to
    download, or unreadable, and `Superseded` if `wanted()` turns false before the download."""
    path = step.paths[sub]
    size = step.size(sub)
    if size is not None and size > MAX_IMAGE_BYTES:
        raise ValueError(f"The image is too large to display ({size // 1024 // 1024} MB).")
    folder = download_dir(app.cache.root, ref, FileInfo(path, size, step.identity(sub)))
    target = folder / path
    cached = target.is_file() and (size is None or target.stat().st_size == size)
    if not cached:
        if not wanted():
            raise Superseded()
        app.cache.prune_dir_sometimes(DOWNLOAD_NAMESPACE, DOWNLOAD_CACHE_BYTES)
        app.client.download_file(ref, path, folder)
    try:
        return make_thumbnail(target), target
    except IMAGE_ERRORS:
        if not cached:
            raise
        target.unlink(missing_ok=True)
        target.with_name(f"{target.stem}.thumb{THUMBNAIL_SIDE}.png").unlink(missing_ok=True)
        app.client.download_file(ref, path, folder)
        return make_thumbnail(target), target


def make_frame(path: Path, request: FrameRequest | None) -> Frame | None:
    """`path` scaled for `request` (from the cache when it was made before), sixel-encoded too when the
    widget draws sixels. None without a request (the widget had no size yet: it scales the file itself)."""
    if request is None:
        return None
    key = FRAMES.key(path, request)
    frame = FRAMES.get(key)
    if frame is None:
        frame = prepare_frame(path, request)
        if request.background is not None:
            from .sixelimage import PreEncoded, attach_sixel, encode_sixel

            data = encode_sixel(frame.image, None, request.background)
            attach_sixel(frame.image, PreEncoded(frame.disp, (request.cell_w, request.cell_h), request.background, data))
        FRAMES.put(key, frame)
    return frame


def fetch_frame(
    app: "WandbCliApp",
    ref: RunRef,
    step: ImageStep,
    sub: int,
    request: FrameRequest | None,
    wanted: Callable[[], bool] = lambda: True,
) -> tuple[Path, Path, Frame | None]:
    """`(thumbnail, original, frame)` for `step[sub]`: everything slow is done here, in the worker.
    Raises like `fetch_image`, and `Superseded` when the image stopped being wanted on the way."""
    thumb, original = fetch_image(app, ref, step, sub, wanted)
    if not wanted():
        raise Superseded()
    return thumb, original, make_frame(thumb, request)


def fetch_thumbnail(app: "WandbCliApp", ref: RunRef, step: ImageStep, sub: int) -> Path:
    """The image `sub` of `step` of the run, as a file a widget can draw. Raises if it is too large
    to display, cannot be downloaded or is not a readable image."""
    return fetch_image(app, ref, step, sub)[0]
