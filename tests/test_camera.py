import asyncio
import io
from collections import namedtuple
from fractions import Fraction
from unittest.mock import AsyncMock, MagicMock, patch

import av
import numpy as np
import pytest
from hikconnect.exceptions import SnapshotError
from homeassistant.components.camera import async_get_image
from homeassistant.core import HomeAssistant
from homeassistant.core_config import async_process_ha_core_config
from homeassistant.helpers import entity_registry as er
from homeassistant.setup import async_setup_component
from pytest_homeassistant_custom_component.common import MockConfigEntry

from custom_components.hikconnect.camera import STALE_AFTER, _resize, _rtsp_server
from custom_components.hikconnect.const import DOMAIN

JPEG = b"\xff\xd8jpeg"
# same shape as hikconnect.stream.Frame
Frame = namedtuple("Frame", "codec pts data keyframe")


def _h264_frames(count=50, fps=25):
    """Encode a moving gradient as Annex-B H.264 access units."""
    ctx = av.CodecContext.create("libx264", "w")
    ctx.width, ctx.height, ctx.pix_fmt = 320, 240, "yuv420p"
    ctx.time_base = Fraction(1, fps)
    ctx.options = {"g": str(fps), "bf": "0", "tune": "zerolatency"}
    packets = []
    for i in range(count):
        img = np.full((240, 320, 3), (i * 5) % 256, dtype=np.uint8)
        frame = av.VideoFrame.from_ndarray(img, format="rgb24").reformat(format="yuv420p")
        frame.pts = i
        packets += ctx.encode(frame)
    packets += ctx.encode(None)
    return [(bytes(p), p.is_keyframe) for p in packets]


async def _agen(items):
    for i in items:
        yield i


async def _live_stream(serial, channel, main_stream=True, verification_code=None):
    units, pts = _h264_frames(), 0
    while True:
        for data, keyframe in units:
            yield Frame("h264", pts, data, keyframe)
            pts += 3600
            await asyncio.sleep(0.04)


class FakePush:
    """hikconnect.push.Push which is connected and delivers what a test sends."""

    def __init__(self, on_message, state=None, on_state=None):
        self.on_message = on_message
        self.connected = asyncio.Event()
        self.connected.set()

    async def run(self):
        """Returns at once, tests wait for background tasks."""


def _api():
    api = MagicMock()
    api.push = MagicMock(side_effect=FakePush)
    api.login = AsyncMock()
    api.is_refresh_login_needed.return_value = False
    api.get_devices = lambda: _agen([{
        "id": "DS-KV-1", "name": "Doorbell", "serial": "D1", "type": "DS-KV6113",
        "version": "V1", "locks": {1: 1}, "local_ip": None, "wan_ip": None,
        "is_online": True, "wifi_signal": None, "update_available": False, "is_encrypted": True, "talk": 1,
        "relays": 0, "is_intercom": False,
    }])
    api.get_cameras = lambda serial: _agen([
        {"id": "cam1", "name": "Entrance", "channel_number": 1, "signal_status": 1, "is_shown": 1},
        {"id": "cam2", "name": "Hidden", "channel_number": 2, "signal_status": 1, "is_shown": 0},
        # intercom channel without a lock, issue #54
        {"id": "cam3", "name": "Phantom", "channel_number": 3, "signal_status": 0, "is_shown": 1},
    ])
    api.get_areas = lambda serial: _agen([])
    api.get_call_status = AsyncMock(return_value={"status": "idle", "info": {}})
    api.get_snapshot = AsyncMock(return_value=JPEG)
    api.live_stream = MagicMock(side_effect=_live_stream)
    api.close = AsyncMock()
    return api


async def _setup(hass, api, **options):
    entry = MockConfigEntry(
        domain=DOMAIN, version=2,
        data={"username": "u", "password": "p", "base_url": "https://api.hik-connect.com"},
        options={"verification_code": "ABCDEF", **options},
    )
    entry.add_to_hass(hass)
    with patch("custom_components.hikconnect.HikConnect", return_value=api):
        assert await hass.config_entries.async_setup(entry.entry_id)
        await hass.async_block_till_done()
    return entry


UID = "hikconnect-DS-KV-1-cam1-camera"


def _entity_id(hass, suffix=""):
    return er.async_get(hass).async_get_entity_id("camera", DOMAIN, UID + suffix)


def _camera(hass, suffix=""):
    """Camera object of channel 1: "" = sub-stream, "m" = main stream, "t" = H.264."""
    cameras = hass.data[DOMAIN]["cameras"]
    return next(c for path, c in cameras.items() if path.endswith("/D1/1" + suffix))


def _real_jpeg(width=352, height=288):
    from PIL import Image

    out = io.BytesIO()
    Image.new("RGB", (width, height), (200, 120, 40)).save(out, format="JPEG")
    return out.getvalue()


def _image_size(data):
    from PIL import Image

    with Image.open(io.BytesIO(data)) as img:
        return img.size


async def test_camera(hass: HomeAssistant):
    api = _api()
    entry = await _setup(hass, api)
    # a camera of a skipped channel registered by a previous version is removed on reload
    registry = er.async_get(hass)
    stale = registry.async_get_or_create(
        "camera", DOMAIN, "hikconnect-DS-KV-1-cam3-camera", config_entry=entry
    )
    with patch("custom_components.hikconnect.HikConnect", return_value=api):
        assert await hass.config_entries.async_reload(entry.entry_id)
        await hass.async_block_till_done()
    assert registry.async_get(stale.entity_id) is None

    # sub-stream (original unique_id), main stream and H.264 entity per shown channel
    assert len(hass.states.async_entity_ids("camera")) == 3
    sub, main, h264 = (_entity_id(hass, s) for s in ("", "-main", "-h264"))
    assert None not in (sub, main, h264)
    assert hass.states.get(sub).attributes["stream"] == "sub"
    assert hass.states.get(main).attributes["stream"] == "main"
    assert hass.states.get(h264).attributes["stream"] == "sub-h264"

    image = await async_get_image(hass, sub)
    assert image.content == JPEG
    api.get_snapshot.assert_awaited_once_with("D1", 1, is_encrypted=True, verification_code="ABCDEF")

    await async_get_image(hass, sub)
    assert api.get_snapshot.await_count == 1, "second call within interval must be cached"
    assert (await async_get_image(hass, main)).content == JPEG
    with patch("custom_components.hikconnect.camera._resize", return_value=b"wide") as resize:
        assert (await async_get_image(hass, h264)).content == b"wide"
        assert (await async_get_image(hass, h264)).content == b"wide"
    resize.assert_called_once_with(JPEG, (1024, 576))  # 16:9 like its video, resized once
    assert api.get_snapshot.await_count == 1, "the entities of a channel share one capture"

    camera = _camera(hass)
    camera.async_write_ha_state()
    state = hass.states.get(sub)
    assert state.attributes["snapshot_time"] is not None
    assert state.attributes["snapshot_stale"] is False

    result = await hass.config_entries.options.async_init(entry.entry_id)
    assert "verification_code" in [str(k) for k in result["data_schema"].schema]


async def _no_response(*args, **kwargs):
    await asyncio.sleep(3600)


@pytest.mark.parametrize("snapshot_error", [SnapshotError("meta 2009"), _no_response])
async def test_snapshot_failure_keeps_last_image(hass: HomeAssistant, snapshot_error, caplog):
    """A failed capture keeps the last image and never opens a live stream."""
    api = _api()
    await _setup(hass, api)
    entity_id = _entity_id(hass)
    camera = _camera(hass)
    assert (await async_get_image(hass, entity_id)).content == JPEG

    api.get_snapshot.side_effect = snapshot_error
    camera._shared.image_time = 0  # next request captures again
    with patch("custom_components.hikconnect.camera.SNAPSHOT_TIMEOUT", 0.1):
        assert (await async_get_image(hass, entity_id)).content == JPEG
    assert api.get_snapshot.await_count == 2
    api.live_stream.assert_not_called()
    assert "No snapshot" not in caplog.text, "one failure is not an outage yet"


async def test_no_signal(hass: HomeAssistant, caplog):
    """Stale or missing captures give a NO SIGNAL image, warned about once."""
    real = _real_jpeg()
    api = _api()
    api.get_snapshot.return_value = real
    await _setup(hass, api)
    entity_id = _entity_id(hass)
    camera = _camera(hass)
    snap = camera._shared
    assert (await async_get_image(hass, entity_id)).content == real

    # captures keep failing: the failure that makes the image stale before the next
    # attempt warns, the image itself is still the last one until STALE_AFTER
    api.get_snapshot.side_effect = SnapshotError("code 2003")
    snap.ok_time -= STALE_AFTER - 1
    snap.image_time = 0
    assert (await async_get_image(hass, entity_id)).content == real
    assert caplog.text.count("No snapshot of") == 1

    # after STALE_AFTER: the last image dimmed with NO SIGNAL
    snap.ok_time -= 2
    image = (await async_get_image(hass, entity_id)).content
    assert image != real
    assert _image_size(image) == (352, 288)
    camera.async_write_ha_state()
    assert hass.states.get(entity_id).attributes["snapshot_stale"] is True

    snap.image_time = 0
    again = (await async_get_image(hass, entity_id)).content
    assert again == image, "drawn once per outage"
    assert caplog.text.count("No snapshot of") == 1, "one warning per outage"
    api.live_stream.assert_not_called()

    # captures are back
    api.get_snapshot.side_effect = None
    snap.image_time = 0
    assert (await async_get_image(hass, entity_id)).content == real
    assert "are back" in caplog.text


async def test_no_signal_without_any_image(hass: HomeAssistant):
    """Before the first successful capture clients get a black NO SIGNAL frame, not an error."""
    api = _api()
    api.get_snapshot.side_effect = SnapshotError("code 2003")
    await _setup(hass, api)
    image = (await async_get_image(hass, _entity_id(hass))).content
    assert _image_size(image) == (352, 288)
    api.live_stream.assert_not_called()


async def test_h264_stream_source(hass: HomeAssistant, socket_enabled):
    api = _api()
    await _setup(hass, api)
    h264, sub = _camera(hass, "t"), _camera(hass)
    port = (await _rtsp_server(hass)).port

    # every entity is served by the integration's RTSP server
    assert await h264.stream_source() == f"rtsp://127.0.0.1:{port}/{h264.stream_path}?auth={h264.token}"
    assert await sub.stream_source() == f"rtsp://127.0.0.1:{port}/{sub.stream_path}?auth={sub.token}"

    # the H.264 entity transcodes the sub-stream's frames to 16:9
    frames = []
    agen = h264.frames()
    async for frame in agen:
        frames.append(frame)
        if len(frames) == 5:
            break
    await agen.aclose()
    assert all(f.codec == "h264" for f in frames)
    assert frames[0].keyframe
    assert set(h264.parameter_sets) == {7, 8}
    decoder = av.CodecContext.create("h264", "r")
    image = decoder.decode(av.Packet(frames[0].data))[0]
    assert (image.width, image.height) == (1024, 576)


async def test_h264_codec_known_before_first_frame(hass: HomeAssistant):
    """The RTSP server describes the transcoded copy at once, whatever the camera sends."""
    await _setup(hass, _api())
    assert _camera(hass, "t").codec == "h264"
    assert _camera(hass).codec is None, "the original one learns it from the first stream"


async def test_verification_code_per_device(hass: HomeAssistant):
    api = _api()
    entry = await _setup(hass, api, verification_codes={"D1": "DEVICE"})
    entity_id = _entity_id(hass)
    await async_get_image(hass, entity_id)
    api.get_snapshot.assert_awaited_once_with("D1", 1, is_encrypted=True, verification_code="DEVICE")

    result = await hass.config_entries.options.async_init(entry.entry_id)
    result = await hass.config_entries.options.async_configure(
        result["flow_id"],
        {"scan_interval_minutes": 15, "indoor_station_scan_interval_seconds": 60},
    )
    assert result["step_id"] == "devices"
    assert "D1" in [str(k) for k in result["data_schema"].schema]
    with patch("custom_components.hikconnect.HikConnect", return_value=api):
        result = await hass.config_entries.options.async_configure(result["flow_id"], {"D1": ""})
        await hass.async_block_till_done()
    assert result["data"]["verification_codes"] == {}


def test_resize():
    from PIL import Image

    src = io.BytesIO()
    Image.new("RGB", (352, 288)).save(src, "JPEG")
    assert Image.open(io.BytesIO(_resize(src.getvalue(), (1024, 576)))).size == (1024, 576)


async def test_coordinator_keeps_polling(hass: HomeAssistant):
    """The device coordinator renews the cloud session, so it polls without enabled entities."""
    api = _api()
    await _setup(hass, api)
    assert hass.data[DOMAIN]["coordinator"]._listeners
