"""The widget used for "auto" mode, with fixes for textual-image's sixel widget.

textual-image's own sixel widget (0.12.0 in particular) can draw outside its area:
- after the image it leaves the cursor one row BELOW the image; Textual then writes the rest of
  that line (and a newline) there, which blanks part of the bar underneath or, on the last screen
  row, scrolls the whole terminal (the header/key bar appear twice);
- it leaves the rows of the image empty instead of clearing them, so an old image can linger
  next to a new, differently sized one after zooming or panning;
- a sixel is drawn in bands of 6 pixels, so an image whose height is not a multiple of 6 runs a
  few pixels into the row below.
`SafeSixelImage` keeps everything inside the widget's own cells.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from typing import Iterable

try:
    if sys.__stdin__ is None or not sys.__stdin__.isatty():
        import textual_image._terminal as _ti_term

        _ti_term.is_tty = False
except Exception:
    pass

import textual_image.widget as tiw
from rich.control import Control
from rich.segment import ControlType, Segment
from rich.style import Style
from textual.geometry import Region, Size
from textual.strip import Strip
from textual.widgets import Static
from textual_image._sixel import image_to_sixels
from textual_image.widget.sixel import Image as SixelImage
from textual_image.widget.sixel import _CachedSixels, _ImageSixelImpl, _NoopRenderable

from ..plain import plain

SIXEL_BAND = 6  # pixel rows per sixel band
PRE_ENCODED = "_wbt_sixel"  # attribute of a PIL image carrying its `PreEncoded` sixel data
_NULL = Style()


def encode_sixel(image, sixel_options=None, background=None) -> str:
    """The sixel data `_SafeSixelImpl` draws for `image` (already at its final pixel size). Thread-safe, so a
    worker can encode an image before it reaches the screen."""
    height = image.height - image.height % SIXEL_BAND  # never spill into the row below
    if height and height != image.height:
        image = image.crop((0, 0, image.width, height))
    data = image_to_sixels(image, sixel_options, background)
    # Do not advance the cursor another band below the last pixel row.
    return data[:-3] + "\x1b\\" if data.endswith("-\x1b\\") else data


@dataclass(frozen=True)
class PreEncoded:
    """Sixel data made in advance for an image shown at exactly `cells` (width, height) with `cell_px`
    pixels per cell on `background`."""

    cells: tuple[int, int]
    cell_px: tuple[int, int]
    background: tuple
    data: str


def attach_sixel(image, encoded: PreEncoded) -> None:
    """Hand `encoded` to whichever sixel widget is given `image`, so it does not encode it again."""
    setattr(image, PRE_ENCODED, encoded)


def seeded_cache(image, encoded: PreEncoded) -> _CachedSixels | None:
    """A cache entry of textual-image's sixel widget holding `encoded`. Built by field name because
    the entry differs between versions (0.14 added `background_matters`); with fields this does not
    know, nothing is seeded and the widget simply encodes the image itself."""
    w, h = encoded.cells
    values = {
        "image": image,
        "content_crop": Region(0, 0, w, h),
        "content_size": Size(w, h),
        "terminal_sizes": encoded.cell_px,
        "sixel_options": None,
        "background": encoded.background,
        "sixel_data": encoded.data,
        "background_matters": True,  # the data was encoded on this background: only valid on it
    }
    if not set(_CachedSixels._fields) <= values.keys():
        return None
    return _CachedSixels(**{name: values[name] for name in _CachedSixels._fields})


class _SafeSixelImpl(_ImageSixelImpl, can_focus=False, inherit_css=False):
    DEFAULT_CSS = "_SafeSixelImpl { width: 100%; height: 100%; }"

    def __init__(self, image=None, sixel_options=None) -> None:
        super().__init__(image, sixel_options)
        encoded = getattr(image, PRE_ENCODED, None)
        if isinstance(encoded, PreEncoded) and sixel_options is None:
            # Seed the widget's own one-entry cache: if the widget ends up at exactly that size, cell
            # size and background, the data is used as is; anything else misses and is encoded as usual.
            self._cached_sixels = seeded_cache(image, encoded)

    def render_lines(self, crop: Region) -> list[Strip]:
        lines = super().render_lines(crop)
        if not lines:
            return lines
        _, color = self.background_colors
        clear = Segment(" " * crop.width, Style(bgcolor=color.rich_color))
        out = [Strip([clear], cell_length=crop.width) for _ in lines[:-1]]
        sixel = [s for s in lines[-1] if "\x1b" in s.text]  # cursor moves + sixel data
        out.append(Strip([clear, *sixel], cell_length=crop.width))
        return out

    def _image_to_sixels(self, image, sixel_options=None, background=None) -> str:
        return encode_sixel(image, sixel_options, background)

    def _get_sixel_segments(self, sixel_data: str) -> Iterable[Segment]:
        region = self.screen.find_widget(self).visible_region
        ctrl = ((ControlType.CURSOR_FORWARD, 0),)
        return [
            Segment(Control.move_to(region.x, region.y).segment.text, style=_NULL, control=ctrl),
            Segment(sixel_data, style=_NULL, control=ctrl),
            # right of the image on its LAST row, where Textual continues that line
            Segment(Control.move_to(region.right, region.bottom - 1).segment.text, style=_NULL, control=ctrl),
        ]


class SafeSixelImage(SixelImage, Renderable=_NoopRenderable):
    """textual-image's sixel widget, drawing strictly inside its own cells."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        if hasattr(self, "on_error") and self.on_error is None:
            self.on_error = lambda exc: Static(plain(f"Could not render image: {exc}"))

    def compose(self):
        yield _SafeSixelImpl(self.image, self._sixel_options)


# What "auto" means: the dedicated sixel widget on sixel terminals (NEVER AutoImage there, which
# leaves a blank area), otherwise the library's best choice (kitty graphics or character cells).
BEST_IMAGE = SafeSixelImage if tiw.Image is SixelImage else tiw.Image
