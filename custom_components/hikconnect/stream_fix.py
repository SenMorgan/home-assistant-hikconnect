"""Workaround for quick stream reopens relayed without a session key (hikconnect library).

When a stream of a channel is reopened less than ~10 s after its previous session closed,
the cloud often relays the device stream that is still running on the plain media channel
(0x01) as ECDH packages (``24 02 00 ...``) without the type-1 package carrying the session
key. The library treats channel 0x01 as plain media and drops the data silently, so the
session idles for 20 s, then reconnects too early again: live view freezes in a loop.
Seen in 43 % of the sessions opened < 10 s after a close, ~8 % later; no known key fits.

Workaround (the proper fix belongs into the library):
- a session that gets ECDH packages on channel 0x01 is given up at once;
- a reopen within REOPEN_GAP s after the last close of that channel uses a plain (non-ECDH)
  connection, which gets a fresh stream. Waiting instead makes stream consumers (HA stream,
  go2rtc) give up after ~10 s.

It wraps private functions of ``hikconnect.stream``, so it is only installed for the library
versions it was written against.
"""

from __future__ import annotations

import logging
import re
import time
from importlib.metadata import PackageNotFoundError, version

_LOGGER = logging.getLogger(__name__)

# library versions with the same _session/_decrypt_media internals
SUPPORTED_VERSIONS = {"3.2.6", "3.2.7", "3.2.8", "3.5.1", "3.5.2", "3.5.3"}
# seconds after the last close of a channel during which a reopen goes plain
REOPEN_GAP = 12
# start of an ECDH data package (type 2) of the envelope
ECDH_DATA = b"\x24\x02\x00"


def _channel(target) -> str:
    """dev/chn/stream of a stream target, from its first URL."""
    match = re.search(r"dev=([^&]+)&chn=(\d+)&stream=(\d)", target.urls[0] if target.urls else "")
    return "/".join(match.groups()) if match else "?"


def install(stream=None) -> bool:
    """Wrap the library's stream internals once; False when the library is not supported."""
    if stream is None:
        from hikconnect import stream  # pylint: disable=import-outside-toplevel

        try:
            lib_version = version("hikconnect")
        except PackageNotFoundError:
            lib_version = None
        if lib_version not in SUPPORTED_VERSIONS:
            _LOGGER.warning(
                "Quick reopen workaround not installed: hikconnect %s is not one of %s",
                lib_version,
                ", ".join(sorted(SUPPORTED_VERSIONS)),
            )
            return False
    if getattr(stream, "_hikconnect_reopen_fix", False):
        return True
    if not all(hasattr(stream, a) for a in ("_session", "_decrypt_media", "_Lost", "CHANNEL_MEDIA")):
        _LOGGER.warning("Quick reopen workaround not installed: library internals changed")
        return False

    orig_session = stream._session
    orig_decrypt = stream._decrypt_media
    last_close: dict[str, float] = {}

    def decrypt(envelope, channel, body):
        if channel == stream.CHANNEL_MEDIA and body[:3] == ECDH_DATA:
            raise stream._Lost("relayed stream without session key on the plain media channel")
        return orig_decrypt(envelope, channel, body)

    async def session(target, key):
        chan = _channel(target)
        since = time.monotonic() - last_close.get(chan, float("-inf"))
        if since < REOPEN_GAP and target.public_key:
            target = target._replace(public_key=None)
            _LOGGER.debug("Reopening %s %.1f s after the last close in plain mode", chan, since)
        try:
            async for unit in orig_session(target, key):
                yield unit
        finally:
            last_close[chan] = time.monotonic()

    stream._decrypt_media = decrypt
    stream._session = session
    stream._hikconnect_reopen_fix = True
    _LOGGER.debug("Quick reopen workaround installed")
    return True
