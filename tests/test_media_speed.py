"""Images and audio stay fast: frames are made in the worker (scaled and sixel-encoded there), kept in a
small cache, work for a step that was left is dropped, and a comparison only fetches the runs whose
image/clip actually changes when the slider moves."""

from types import SimpleNamespace as NS

import pytest
from PIL import Image
from textual.geometry import Region, Size

from conftest import FakePlayer
from wandb_cli_tool import config
from wandb_cli_tool.api import RunRef
from wandb_cli_tool.charts import AUDIO, ChartSpec, Customization
from wandb_cli_tool.config import Credentials
from wandb_cli_tool.images import ImageStep
from wandb_cli_tool.imageview import FrameRequest, prepare_frame
from wandb_cli_tool.layout_store import project_key
from wandb_cli_tool.screens import imagefetch
from wandb_cli_tool.screens.imagefetch import FrameCache, Superseded, fetch_image, make_frame
from wandb_cli_tool.screens.sixelimage import PRE_ENCODED, _SafeSixelImpl, encode_sixel

BG = (0, 0, 0, 1.0)


def picture(path, size=(400, 200), color=(200, 30, 30)):
    Image.new("RGB", size, color).save(path)
    return path


def test_a_frame_is_scaled_to_exactly_the_pixels_its_widget_draws(tmp_path):
    path = picture(tmp_path / "a.png")
    frame = prepare_frame(path, FrameRequest(40, 20, 10, 20))
    assert frame.source_size == (400, 200)
    w, h = frame.disp
    assert frame.image.size == (w * 10, h * 20) and w <= 40 and h <= 20
    assert w == 40 or h == 20  # fitted: touches the area's edge
    paletted = picture(tmp_path / "p.png")
    Image.open(paletted).convert("P").save(paletted)
    assert prepare_frame(paletted, FrameRequest(10, 5, 10, 20)).image.mode == "RGB"  # sixel/unicode-ready
    small = picture(tmp_path / "s.png", size=(8, 8))
    assert prepare_frame(small, FrameRequest(40, 20, 10, 20)).image.size == (8, 8)  # never enlarged...
    sixel = prepare_frame(small, FrameRequest(40, 20, 10, 20, BG))
    assert sixel.image.size == (sixel.disp[0] * 10, sixel.disp[1] * 20)  # ...except to be sixel-encoded exactly


def test_sixel_data_is_encoded_in_the_worker_and_used_by_the_widget_as_is(tmp_path, monkeypatch):
    monkeypatch.setattr(imagefetch, "FRAMES", FrameCache())
    path = picture(tmp_path / "a.png")
    request = FrameRequest(30, 10, 10, 20, BG)
    frame = make_frame(path, request)
    encoded = getattr(frame.image, PRE_ENCODED)
    assert encoded.data == encode_sixel(frame.image, None, BG) and encoded.cells == frame.disp
    assert make_frame(path, request) is frame  # the cache: going back to a step costs nothing

    impl = _SafeSixelImpl(frame.image)
    w, h = frame.disp
    # the widget's own cache is seeded: drawn at that size, cell size and background, nothing is encoded
    assert impl._cached_sixels.is_hit(frame.image, Region(0, 0, w, h), Size(w, h), (10, 20), None, BG)
    assert impl._cached_sixels.sixel_data == encoded.data
    assert not impl._cached_sixels.is_hit(frame.image, Region(0, 0, w, h), Size(w, h), (10, 20), None, (9, 9, 9, 1.0))
    assert _SafeSixelImpl(Image.new("RGB", (5, 5)))._cached_sixels is None  # an ordinary image: as before


def test_without_a_size_or_a_sixel_terminal_no_sixel_work_is_done(tmp_path, monkeypatch):
    monkeypatch.setattr(imagefetch, "FRAMES", FrameCache())
    path = picture(tmp_path / "a.png")
    assert make_frame(path, None) is None  # the widget had no size yet: it scales the file itself
    frame = make_frame(path, FrameRequest(30, 10, 10, 20))  # not a sixel widget
    assert not hasattr(frame.image, PRE_ENCODED)


def test_the_frame_cache_forgets_the_oldest_and_notices_a_changed_file(tmp_path):
    cache = FrameCache(size=2)
    paths = [picture(tmp_path / f"{i}.png") for i in range(3)]
    request = FrameRequest(10, 5, 10, 20)
    keys = [FrameCache.key(p, request) for p in paths]
    for key, path in zip(keys, paths):
        cache.put(key, prepare_frame(path, request))
    assert cache.get(keys[0]) is None and cache.get(keys[2]) is not None
    picture(paths[2], size=(300, 300))
    assert FrameCache.key(paths[2], request) != keys[2]


def test_an_image_no_longer_wanted_is_not_downloaded(tmp_path):
    downloads = []
    app = NS(
        cache=NS(root=tmp_path, prune_dir_sometimes=lambda *a: None),
        client=NS(download_file=lambda ref, name, dest: downloads.append(name)),
    )
    step = ImageStep(5, ("media/images/a.png",), ("h",), (10,))
    with pytest.raises(Superseded):
        fetch_image(app, RunRef("e", "p", "r"), step, 0, wanted=lambda: False)
    assert downloads == []


# ---- comparisons: only what changes is fetched ------------------------------------------------------


async def test_moving_the_compare_slider_fetches_only_the_runs_whose_image_changes(monkeypatch):
    from test_compare_screen import MediaClient, compare, make, media_layout, settle, show_panel
    from wandb_cli_tool.screens import compare as compare_mod
    from wandb_cli_tool.screens.compare_widgets import CompareImageView

    fetched = []
    real = compare_mod.fetch_frame

    def recording(app, ref, step, sub, request, wanted=lambda: True):
        fetched.append(f"{ref.id}_{step.step}")
        return real(app, ref, step, sub, request, wanted)

    monkeypatch.setattr(compare_mod, "fetch_frame", recording)
    app = make(MediaClient)
    media_layout(app)
    async with app.run_test(size=(150, 50)) as pilot:
        screen = await compare(pilot, 0, 1, 2)
        await show_panel(pilot, screen, "Media")
        [view] = screen.query(CompareImageView)
        assert sorted(fetched) == ["id1_30", "id3_40"]
        first_run_frame = view.query("ZoomableImage").first()._frame
        fetched.clear()
        view.focus()
        await pilot.press("left")  # step 30: run 1 still shows its step 30, run 3 moves to step 20
        await settle(pilot, 8)
        assert view.target == 30 and fetched == ["id3_20"]
        assert view.query("ZoomableImage").first()._frame is first_run_frame  # untouched
        assert set(view._shown) == {0, 2}  # both are shown (and Enter opens both)
        fetched.clear()
        await pilot.press("left")  # step 20: run 1 moves, run 3 already shows step 20
        await settle(pilot, 8)
        assert fetched == ["id1_20"]


async def test_a_compared_clip_that_stays_the_same_keeps_its_waveform_and_keeps_playing(monkeypatch):
    from test_audio import AudioCompareClient
    from test_compare_screen import compare, settle, show_panel
    from wandb_cli_tool.app import WandbCliApp
    from wandb_cli_tool.screens import compare as compare_mod
    from wandb_cli_tool.screens.compare_widgets import CompareAudioView

    fetched = []
    real = compare_mod.fetch_audio

    def recording(app, ref, step, sub, wanted=lambda: True):
        fetched.append(f"{ref.id}_{step.step}")
        return real(app, ref, step, sub, wanted)

    monkeypatch.setattr(compare_mod, "fetch_audio", recording)
    config.save(Credentials("k", "me"))
    player = FakePlayer()
    app = WandbCliApp(client_factory=AudioCompareClient, audio_player=player)
    app.layout_store.save(project_key("me", "alpha"), Customization(panels=["Sounds"], added={"Sounds": [ChartSpec("clips", kind=AUDIO)]}))
    async with app.run_test(size=(150, 50)) as pilot:
        screen = await compare(pilot, 0, 1, 2)
        await show_panel(pilot, screen, "Sounds")
        [view] = screen.query(CompareAudioView)
        assert sorted(fetched) == ["id1_30", "id3_40"]
        fetched.clear()
        view.focus()
        await pilot.press("space")  # listening to run 1: its step 30
        await settle(pilot)
        assert player.playing and player.played[-1].name == "id1_30.wav"
        waveform = view.players()[0].waveform
        await pilot.press("left")  # step 30: run 1's clip is the same one, run 3's changes
        await settle(pilot, 6)
        assert fetched == ["id3_20"] and view.players()[0].waveform is waveform
        assert player.playing and len(player.played) == 1  # not interrupted
        await pilot.press("left")  # step 20: run 1's clip changes, so what it played stops
        await settle(pilot, 6)
        assert not player.playing and "id1_20" in fetched


async def test_in_a_mounted_sixel_widget_the_ui_thread_encodes_nothing(tmp_path, monkeypatch):
    """The background and sizes read on the UI thread for the request are exactly what the sixel widget
    checks when it draws, so the worker's data is used and nothing is encoded while drawing."""
    from textual.app import App

    from wandb_cli_tool.screens import sixelimage
    from wandb_cli_tool.screens.image_viewer import ZoomableImage
    from wandb_cli_tool.screens.sixelimage import SafeSixelImage

    monkeypatch.setattr(imagefetch, "FRAMES", FrameCache())
    path = picture(tmp_path / "a.png")

    class One(App):
        def compose(self):
            yield ZoomableImage(widget_cls=SafeSixelImage, interactive=False)

    app = One()
    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        zoom = app.query_one(ZoomableImage)
        request = zoom.frame_request()
        assert request is not None and request.background is not None
        frame = make_frame(path, request)  # what the worker does
        encoded = []
        monkeypatch.setattr(sixelimage, "encode_sixel", lambda *a, **k: encoded.append(a) or "")
        zoom.set_image(path, path, frame)
        for _ in range(3):
            await pilot.pause()
        impl = app.query_one(sixelimage._SafeSixelImpl)
        assert impl.content_size == Size(*frame.disp)
        assert encoded == [] and impl._cached_sixels.sixel_data == getattr(frame.image, PRE_ENCODED).data
        assert zoom.source_size == (400, 200) and zoom._source is None  # nor was the file decoded here


@pytest.mark.parametrize("extra", [(), ("background_matters",), ("background_matters", "unknown_future_field")])
def test_seeding_the_sixel_cache_works_with_every_textual_image_version(monkeypatch, extra):
    """textual-image 0.14 added `background_matters` to the cache entry (passing 7 fields crashed the
    app on entering an Images panel); a field this code does not know means no seeding, never a crash."""
    from typing import NamedTuple

    from wandb_cli_tool.screens import sixelimage

    fields = ["image", "content_crop", "content_size", "terminal_sizes", "sixel_options", "background", "sixel_data"]
    entry = NamedTuple("_CachedSixels", [(f, object) for f in [*fields, *extra]])
    monkeypatch.setattr(sixelimage, "_CachedSixels", entry)
    image = Image.new("RGB", (40, 40))
    encoded = sixelimage.PreEncoded((4, 2), (10, 20), BG, "data")
    seeded = sixelimage.seeded_cache(image, encoded)
    if "unknown_future_field" in extra:
        assert seeded is None
    else:
        assert seeded.sixel_data == "data" and seeded.content_size == Size(4, 2) and seeded.background == BG
        assert getattr(seeded, "background_matters", True) is True
