"""H.264 copy of a live stream, transcoded with PyAV (shipped with HA's stream component).

Clients without HEVC support (wall tablets, some browsers) cannot play H.265 devices. The
sub-stream is CIF (352x288) of 16:9 cameras, so the copy is also scaled back to 16:9.
Runs in an executor thread, one access unit at a time.
"""

from fractions import Fraction
import logging

_LOGGER = logging.getLogger(__name__)

# preferred encoders: libx264 in PyAV wheels, openh264 as a fallback
ENCODERS = ("libx264", "libopenh264")
# a key frame (with SPS/PPS in-band) every KEYINT frames, about 1 s at the sub-stream rate:
# HLS segments start at key frames, so players start sooner
KEYINT = 12
TIME_BASE = Fraction(1, 90000)  # the 90 kHz clock of hikconnect frames
# hikconnect codec names -> FFmpeg decoder names
DECODERS = {"h264": "h264", "h265": "hevc"}


class Transcoder:
    """Decode access units of any codec, encode them as H.264 of `size`."""

    def __init__(self, size: tuple[int, int]):
        self.width, self.height = size
        self._decoder = None
        self._encoder = None
        self._codec = None

    def _open_encoder(self):
        import av

        for name in ENCODERS:
            try:
                encoder = av.CodecContext.create(name, "w")
            except (av.error.FFmpegError, ValueError):
                continue
            encoder.width, encoder.height = self.width, self.height
            encoder.pix_fmt = "yuv420p"
            encoder.time_base = TIME_BASE
            encoder.gop_size = KEYINT
            if name == "libx264":
                encoder.options = {
                    "preset": "ultrafast",
                    "tune": "zerolatency",
                    "x264-params": f"keyint={KEYINT}:min-keyint={KEYINT}:repeat-headers=1",
                }
            encoder.open()
            _LOGGER.debug("H.264 encoder %s, %dx%d", name, self.width, self.height)
            return encoder
        raise RuntimeError(f"No H.264 encoder in PyAV, tried {', '.join(ENCODERS)}")

    def feed(self, codec: str, data: bytes, pts: int) -> list[tuple[bytes, bool, int]]:
        """One access unit in, encoded H.264 access units (data, keyframe, pts) out."""
        import av

        if self._decoder is None or codec != self._codec:
            self._decoder = av.CodecContext.create(DECODERS.get(codec, codec), "r")
            self._codec = codec
        if self._encoder is None:
            self._encoder = self._open_encoder()
        out = []
        try:
            images = self._decoder.decode(av.Packet(data))
        except av.error.FFmpegError as exc:
            _LOGGER.debug("Undecodable %s access unit skipped: %s", codec, exc)
            return out
        for image in images:
            image = image.reformat(width=self.width, height=self.height, format="yuv420p")
            image.pts = pts
            image.time_base = TIME_BASE
            for packet in self._encoder.encode(image):
                out.append((bytes(packet), packet.is_keyframe, packet.pts or pts))
        return out
