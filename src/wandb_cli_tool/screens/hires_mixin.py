"""Shared high-resolution Pillow/ZoomableImage rendering lifecycle for plots."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Sequence

from textual import work
from textual.css.query import NoMatches

from ..imageview import Frame, FrameRequest
from .image_viewer import ImageViewerScreen, ZoomableImage

HIRES_RESIZE_DEBOUNCE_S = 0.12


class HiresMixin:
    """Manages debounced resize rendering, worker cancellation, Sixel pre-encoding,
    and viewer-pinned temp file cleanup for widgets containing a `ZoomableImage(id="hires-img")`."""

    def _init_hires(self) -> None:
        self._hires_token = 0
        self._last_hires_req: FrameRequest | None = None
        self._hires_inline_path: Path | None = None
        self._hires_viewer_path: Path | None = None
        self._hires_files: list[Path] = []
        self._viewer_open_counts: dict[Path, int] = {}
        self._hires_resize_timer = None
        self._hires_refresh_queued = False

    def _stop_hires_resize_timer(self) -> None:
        if self._hires_resize_timer is not None:
            self._hires_resize_timer.stop()
            self._hires_resize_timer = None

    def _reset_hires_state(self) -> None:
        self._stop_hires_resize_timer()
        self._last_hires_req = None
        self._hires_token += 1

    def _hires_is_live(self) -> bool:
        return (
            self.is_attached
            and (self.is_mounted or getattr(self, "_did_mount", False))
            and not getattr(self, "_closing", False)
            and not getattr(self, "_pruning", False)
        )

    def _hires_active(self) -> bool:
        raise NotImplementedError

    def _hires_payload(self) -> Any:
        raise NotImplementedError

    def _hires_render_pil(
        self, payload: Any, width_px: int, height_px: int, dark: bool, bg_rgb, *, cell_h: float = 20.0
    ):
        raise NotImplementedError

    def _hires_on_error(self, message: str) -> None:
        pass

    def _hires_img_widget(self) -> ZoomableImage | None:
        if not self._hires_is_live():
            return None
        try:
            return self.query_one("#hires-img", ZoomableImage)
        except NoMatches:
            return None

    def on_unmount(self) -> None:
        self._stop_hires_resize_timer()
        self._hires_token += 1
        self._cleanup_hires_files()

    def _cleanup_hires_files(self, keep: set[Path] | None = None) -> None:
        kept = (keep or set()) | set(self._viewer_open_counts)
        remaining: list[Path] = []
        for path in self._hires_files:
            if path in kept:
                remaining.append(path)
            else:
                try:
                    path.unlink(missing_ok=True)
                except OSError:
                    pass
        self._hires_files = remaining

    def _release_viewer_path(self, path: Path) -> None:
        remaining = self._viewer_open_counts.get(path, 0) - 1
        if remaining > 0:
            self._viewer_open_counts[path] = remaining
        else:
            self._viewer_open_counts.pop(path, None)
        active = (
            {p for p in (self._hires_inline_path, self._hires_viewer_path) if p is not None}
            if self._hires_is_live()
            else set()
        )
        self._cleanup_hires_files(keep=active)

    def _handle_hires_resize(self) -> bool:
        if not self._hires_active() or not self._hires_is_live():
            return False
        zoom_img = self._hires_img_widget()
        if zoom_img is None:
            return True
        req = zoom_img.frame_request()
        if req is not None and req != self._last_hires_req:
            self._stop_hires_resize_timer()
            self._hires_resize_timer = self.set_timer(HIRES_RESIZE_DEBOUNCE_S, self._schedule_hires_render)
        return True

    def _schedule_hires_render(self) -> None:
        self._stop_hires_resize_timer()
        self._hires_refresh_queued = False
        if not self._hires_is_live() or not self._hires_active():
            return
        zoom_img = self._hires_img_widget()
        if zoom_img is None:
            return
        req = zoom_img.frame_request()
        if req is None:
            if not self._hires_refresh_queued:
                self._hires_refresh_queued = True
                self.call_after_refresh(self._schedule_hires_render)
            return
        payload = self._hires_payload()
        if payload is None:
            return
        self._last_hires_req = req
        self._hires_token += 1
        token = self._hires_token
        try:
            dark = bool(self.app.current_theme.dark)
        except Exception:
            dark = True
        theme_bg: tuple[int, int, int] | None = None
        try:
            _, bg_color = zoom_img.background_colors
            theme_bg = (bg_color.r, bg_color.g, bg_color.b)
        except Exception:
            theme_bg = None
        try:
            full_w = max(req.vp_w, self.app.size.width)
            full_h = max(req.vp_h, self.app.size.height - 3)
        except Exception:
            full_w, full_h = req.vp_w, req.vp_h
        self._render_hires_worker(token, payload, req, (full_w, full_h), dark, theme_bg)

    @work(thread=True, exclusive=True, group="hires")
    def _render_hires_worker(
        self,
        token: int,
        payload: Any,
        req: FrameRequest,
        full_cells: tuple[int, int],
        dark: bool,
        theme_bg: tuple[int, int, int] | None = None,
    ) -> None:
        target_w = max(320, req.vp_w * req.cell_w)
        target_h = max(180, req.vp_h * req.cell_h)
        inline_cell_h = max(16.0, float(req.cell_h))
        bg_rgb = req.background[:3] if req.background else theme_bg
        img = self._hires_render_pil(payload, target_w, target_h, dark, bg_rgb, cell_h=inline_cell_h)
        out_dir = self.app.cache.root / "hires_plots"
        out_dir.mkdir(parents=True, exist_ok=True)
        inline_path = out_dir / f"plot_{id(self)}_{token}.png"
        img.save(inline_path, format="PNG")
        screen_px_w = max(640, full_cells[0] * req.cell_w)
        screen_px_h = max(360, full_cells[1] * req.cell_h)
        zoom_headroom = 1.35
        viewer_w = max(target_w, round(screen_px_w * zoom_headroom))
        viewer_h = max(target_h, round(screen_px_h * zoom_headroom))
        # Scale font cell_h with zoom_headroom so text renders 1:1 with terminal cell height when fitted.
        viewer_cell_h = inline_cell_h * (viewer_h / max(1, screen_px_h))
        viewer_img = self._hires_render_pil(payload, viewer_w, viewer_h, dark, bg_rgb, cell_h=viewer_cell_h)
        viewer_path = out_dir / f"plot_{id(self)}_{token}_full.png"
        viewer_img.save(viewer_path, format="PNG")
        if req.background is not None:
            from .sixelimage import PreEncoded, attach_sixel, encode_sixel

            sixel = encode_sixel(img, None, req.background)
            attach_sixel(img, PreEncoded((req.vp_w, req.vp_h), (req.cell_w, req.cell_h), req.background, sixel))
        frame = Frame(img, img.size, (req.vp_w, req.vp_h), req)
        self.app.call_from_thread(self._apply_hires, token, inline_path, viewer_path, frame)

    def _apply_hires(self, token: int, inline_path: Path, viewer_path: Path, frame: Frame) -> None:
        if not self._hires_is_live() or token != self._hires_token or not self._hires_active():
            try:
                inline_path.unlink(missing_ok=True)
                if viewer_path != inline_path:
                    viewer_path.unlink(missing_ok=True)
            except OSError:
                pass
            return
        self._hires_inline_path = inline_path
        self._hires_viewer_path = viewer_path
        new_files = [inline_path] if viewer_path == inline_path else [inline_path, viewer_path]
        self._hires_files.extend(new_files)
        self._cleanup_hires_files(keep=set(new_files))
        zoom_img = self._hires_img_widget()
        if zoom_img is None:
            return
        try:
            zoom_img.set_image(inline_path, viewer_path, frame)
        except Exception as exc:
            self._hires_on_error(f"Could not render high-res image: {exc}")

    def _open_hires_viewer(
        self,
        title: str,
        subtitle: str = "",
        legend: Sequence[tuple[str, str]] = (),
        *,
        on_extra_close: Callable[[], None] | None = None,
    ) -> bool:
        if not self._hires_active():
            return False
        viewer_path = self._hires_viewer_path
        if viewer_path is None or not viewer_path.is_file():
            return False
        self._viewer_open_counts[viewer_path] = self._viewer_open_counts.get(viewer_path, 0) + 1

        def _on_close() -> None:
            self._release_viewer_path(viewer_path)
            if on_extra_close is not None:
                on_extra_close()

        self.app.push_screen(
            ImageViewerScreen(
                [(title, viewer_path, "")],
                title=title,
                subtitle=subtitle,
                legend=legend,
                on_close=_on_close,
            )
        )
        return True
