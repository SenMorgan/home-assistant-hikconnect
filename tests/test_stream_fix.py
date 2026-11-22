import types
from typing import NamedTuple
from unittest.mock import patch

import pytest

from custom_components.hikconnect import stream_fix


class Target(NamedTuple):
    host: str
    port: int
    urls: list
    public_key: bytes | None = None


URL = "ysproto://vtm:8554/live?dev=D1&chn=1&stream=2&cln=55"
TARGET = Target("vtm", 8554, [URL], b"DER")


class Lost(Exception):
    pass


def _fake_stream():
    opened = []

    async def session(target, key):
        opened.append(target)
        yield ("hevc", 0, b"unit")

    def decrypt(envelope, channel, body):
        return body

    module = types.SimpleNamespace(
        _session=session, _decrypt_media=decrypt, _Lost=Lost, CHANNEL_MEDIA=0x01
    )
    return module, opened


async def _consume(module, target):
    return [u async for u in module._session(target, None)]


def test_install_once():
    module, _ = _fake_stream()
    assert stream_fix.install(module)
    wrapped = module._session
    assert stream_fix.install(module)
    assert module._session is wrapped, "installing twice must not wrap twice"


def test_install_refuses_changed_internals():
    module = types.SimpleNamespace(_session=None)
    assert not stream_fix.install(module)


def test_ecdh_data_on_plain_media_channel_is_lost():
    module, _ = _fake_stream()
    stream_fix.install(module)
    with pytest.raises(Lost):
        module._decrypt_media(None, 0x01, b"\x24\x02\x00\x10rest")
    assert module._decrypt_media(None, 0x01, b"\x00\x00\x01video") == b"\x00\x00\x01video"
    assert module._decrypt_media(None, 0x0B, b"\x24\x02\x00rtp") == b"\x24\x02\x00rtp"


async def test_quick_reopen_goes_plain():
    module, opened = _fake_stream()
    stream_fix.install(module)

    assert await _consume(module, TARGET) == [("hevc", 0, b"unit")]
    assert opened[-1].public_key == b"DER", "the first session keeps ECDH"

    await _consume(module, TARGET)
    assert opened[-1].public_key is None, "a quick reopen of the channel goes plain"

    other = TARGET._replace(urls=[URL.replace("chn=1", "chn=2")])
    await _consume(module, other)
    assert opened[-1].public_key == b"DER", "other channels are not affected"

    with patch.object(stream_fix, "REOPEN_GAP", 0):
        await _consume(module, TARGET)
    assert opened[-1].public_key == b"DER", "a reopen after REOPEN_GAP keeps ECDH"


def test_installs_on_the_pinned_library():
    """The real library matches the wrapped internals (manifest pins its version)."""
    from hikconnect import stream

    assert stream_fix.install()
    assert stream._hikconnect_reopen_fix
