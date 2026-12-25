"""Decode images and prepare them as patch-aligned uint8 RGB within the pixel
budget, as the served family's vision tower takes them (ImageFormat): Qwen's
resized into its grid, Inkling's padded to it, Muse Glimmer's resized into
the grid nearest its shape, as its video frames are (videos.py).

The engine handles normalization and vision inference. Grid geometry and a
content digest identify image prefixes; a byte-budgeted cache reuses images
resent in chat history, and gives the pixels the engine asks for.
"""

import base64
import functools
import hashlib
import io
import itertools
import json
import math
import re
import struct
import subprocess
import tempfile
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, replace

from .lru import LRUCache

PATCH = 16
MERGE = 2
FACTOR = PATCH * MERGE
# Inkling 2's tower: 20-pixel patches, merged 2x2 into one token of 40x40.
INKLING_PATCH = 20
INKLING_FACTOR = INKLING_PATCH * MERGE
# Muse Glimmer's tower: 14-pixel patches, merged 2x2 into one token of 28x28
# (patch_size and merge_size of its release's processor_config.json).
MUSE_PATCH = 14
MUSE_FACTOR = MUSE_PATCH * MERGE
# The 8-pixel checkerboard of light and darker grey Inkling's preprocessing
# composites a transparent image onto (transformers' Inkling2ImageProcessor).
CHECKERBOARD = 8
CHECKERBOARD_GREYS = (204, 153)
# Qwen3-VL's shortest_edge floor; the serving cap below is far below the model's.
MIN_PIXELS = 65_536
# Serving default and largest cap: 16,384 patches, the protocol's per-image ceiling.
MAX_PIXELS = 4_194_304
# An image's longer side over its shorter one, at most (Qwen2-VL's smart resize).
MAX_ASPECT = 200
# Bound codec work before full-resolution decode, independently of the model's
# resized input budget, together with a JPEG's scans (MAX_JPEG_SCANS). Ordinary
# screenshots and up to 32 MP photos fit here.
MAX_SOURCE_PIXELS = 32 * 1024 * 1024
# A JPEG of more pixels decodes at a half, a quarter or an eighth of its size
# (libjpeg's scaled decode, Pillow's draft), the smallest still at least the
# size it is resized to. Its own pixels are bounded apart, by this and by its
# scans, as its decoder still passes over every block of a scan's components
# at full size, and holds every block's coefficients, two bytes a sample,
# where it has more than one scan: at twice MAX_SOURCE_PIXELS, about the
# memory of a decode at MAX_SOURCE_PIXELS.
MAX_JPEG_SOURCE_PIXELS = 2 * MAX_SOURCE_PIXELS
# A JPEG decoder passes over every block of a scan's components for each of its
# scans, however few bytes a scan holds: one that codes each block's band as
# zeros in EOB runs takes about 50 bytes, so pixels alone let a file of a few
# megabytes ask for minutes and one at the byte limit for hours. libjpeg's
# default progressive scripts write 6 scans for grey, 10 for YCbCr, 14 for RGB
# and 18 for CMYK.
MAX_JPEG_SCANS = 100
MAX_IMAGE_BYTES = 32 * 1024 * 1024
IMAGE_FORMATS = ("JPEG", "PNG", "WEBP", "GIF")
# Nemotron Omni's processor (Nemotron 3.5 Bolt): each image's patches
# within these bounds.
NEMOTRON_MIN_PATCHES = 1024
NEMOTRON_MAX_PATCHES = 13312
# Its video frames: about this many patches each, two frames to a tubelet.
VIDEO_TARGET_PATCHES = 1024
VIDEO_TUBELET = 2
# Sampling as vLLM's Nemotron loader does it, at the model card's 1080p limits.
VIDEO_FPS = 1.0
VIDEO_MAX_FRAMES = 128
# EVS: the share of a video's tubelet rows dropped as least changed from the
# tubelet before (config.json video_pruning_rate, which HF applies).
VIDEO_PRUNING = 0.7
MAX_VIDEO_BYTES = 256 * 1024 * 1024


class ImageError(ValueError):
    pass


# What Anthropic's API says of an image it cannot process. Its clients act on
# the words: Claude Code replaces that image in the conversation with a note
# and goes on, where any other 400 fails every later request that resends it.
UNPROCESSABLE = "Could not process image"


@dataclass(frozen=True, slots=True)
class PreparedImage:
    grid_height: int
    grid_width: int
    pixels: bytes
    digest_lo: int
    digest_hi: int
    # The side of a grid patch in pixels, the tower's.
    patch: int = PATCH
    # The image's own pixels at the grid's top left, before its padding to
    # whole tokens; zero, the whole grid.
    content_height: int = 0
    content_width: int = 0
    # The frames its pixels hold back to back, each of the grid: one for an
    # image, a temporal group's for a video's (videos.py).
    frames: int = 1
    # The side of the square of merged cells the tower averages into one
    # token after its last norm: one for an image.
    pool: int = 1

    @property
    def tokens(self) -> int:
        """Merged language tokens the image occupies."""
        side = MERGE * self.pool
        return (self.grid_height // side) * (self.grid_width // side)


# What standard base64 decoding is lenient about (decode_base64): ASCII
# whitespace, as `base64` on Linux wraps its output at 76 columns, and the
# URL-safe alphabet's two characters.
_BASE64_LENIENCE = str.maketrans(
    {" ": None, "\t": None, "\n": None, "\r": None, "-": "+", "_": "/"}
)


def decode_base64(encoded: str) -> bytes:
    """The bytes of a base64 text, standard or URL-safe, wrapped or not,
    padded or not; a ValueError for any other text."""
    text = encoded.translate(_BASE64_LENIENCE)
    return base64.b64decode(text + "=" * (-len(text) % 4), validate=True)


def base64_limit(size: int) -> int:
    """The longest base64 text of size bytes that decode_base64 takes,
    which bounds a text before it is decoded: padded, and wrapped at 76
    columns with a two-character break after each line."""
    characters = 4 * ((size + 2) // 3)
    return characters + 2 * ((characters + 75) // 76)


def decode_data_url(url, kind="image", limit=MAX_IMAGE_BYTES) -> bytes:
    if not isinstance(url, str) or not url.startswith("data:"):
        raise ImageError(f"only data: {kind} URLs are supported")
    header, _, encoded = url.partition(",")
    if ";base64" not in header:
        raise ImageError(f"{kind} data URLs must be base64-encoded")
    if len(encoded) > base64_limit(limit):
        raise ImageError(f"{kind} exceeds the size limit")
    try:
        raw = decode_base64(encoded)
    except (ValueError, TypeError) as error:
        raise ImageError(f"{kind} data URL is not valid base64") from error
    if len(raw) > limit:
        raise ImageError(f"{kind} exceeds the size limit")
    return raw


def max_patches(max_pixels: int) -> int:
    """The most patches an image resized within max_pixels can have: its
    sides are whole merge units, so its patch count is a multiple of 4."""
    return max_pixels // (PATCH * PATCH) // 4 * 4


def smart_resize(height: int, width: int, max_pixels: int) -> tuple[int, int]:
    """Upstream Qwen2VL smart-resize: patch/merge-aligned sides inside the
    pixel budget with the aspect ratio preserved as closely as possible."""
    if height <= 0 or width <= 0:
        raise ImageError("image dimensions must be positive")
    if not MIN_PIXELS <= max_pixels <= MAX_PIXELS:
        raise ImageError("invalid image pixel budget")
    if max(height, width) / min(height, width) > MAX_ASPECT:
        raise ImageError(f"absolute aspect ratio must be at most {MAX_ASPECT}")
    h_bar = round(height / FACTOR) * FACTOR
    w_bar = round(width / FACTOR) * FACTOR
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h_bar = max(FACTOR, math.floor(height / beta / FACTOR) * FACTOR)
        w_bar = max(FACTOR, math.floor(width / beta / FACTOR) * FACTOR)
    elif h_bar * w_bar < MIN_PIXELS:
        beta = math.sqrt(MIN_PIXELS / (height * width))
        h_bar = math.ceil(height * beta / FACTOR) * FACTOR
        w_bar = math.ceil(width * beta / FACTOR) * FACTOR
    # Upscaling to the minimum can also overshoot a small serving cap after
    # alignment. The hard cap takes precedence over that soft minimum.
    while h_bar * w_bar > max_pixels:
        if h_bar >= w_bar and h_bar > FACTOR:
            h_bar -= FACTOR
        else:
            w_bar -= FACTOR
    return h_bar, w_bar


def nemotron_resize(height: int, width: int, max_pixels: int) -> tuple[int, int]:
    """Nemotron Omni's _compute_target_patches: about one patch per 16 pixels,
    scaled down into the patch budget or up to its minimum, then each side
    rounded to whole merge units. The serving cap bounds the budget and, as
    in smart_resize, takes precedence over the minimum."""
    if height <= 0 or width <= 0:
        raise ImageError("image dimensions must be positive")
    if not MIN_PIXELS <= max_pixels <= MAX_PIXELS:
        raise ImageError("invalid image pixel budget")
    if max(height, width) / min(height, width) > 200:
        raise ImageError("absolute aspect ratio must be smaller than 200")
    budget = min(max_patches(max_pixels), NEMOTRON_MAX_PATCHES)
    # NVIDIA's processor's own rounding, ties to even: a whole odd count of patches
    # gains one.
    rows, cols = round(height / PATCH + 0.5), round(width / PATCH + 0.5)
    factor = min(math.sqrt(budget / (rows * cols)), 1.0)
    rows, cols = math.floor(factor * rows), math.floor(factor * cols)
    if budget > NEMOTRON_MIN_PATCHES and rows * cols < NEMOTRON_MIN_PATCHES:
        up = math.sqrt(NEMOTRON_MIN_PATCHES / (rows * cols))
        rows, cols = math.ceil(up * rows), math.ceil(up * cols)
    if rows % MERGE:
        if (rows + MERGE - rows % MERGE) * cols <= budget:
            rows += MERGE - rows % MERGE
        else:
            rows = max(MERGE, rows - rows % MERGE)
    if cols % MERGE:
        if rows * (cols + MERGE - cols % MERGE) <= budget:
            cols += MERGE - cols % MERGE
        else:
            cols = max(MERGE, cols - cols % MERGE)
    # The minimum's ceilings can overshoot a budget just above it.
    while rows * cols > budget:
        if rows >= cols:
            rows -= MERGE
        else:
            cols -= MERGE
    return rows * PATCH, cols * PATCH


def video_resize(height: int, width: int) -> tuple[int, int]:
    """Nemotron Omni's _compute_target_patches_video: VIDEO_TARGET_PATCHES
    patches at the frame's aspect ratio, each side rounded up to whole merge
    units where that stays within them, else both down."""
    aspect = width / max(height, 1)
    rows = max(round(math.sqrt(VIDEO_TARGET_PATCHES / aspect)), 1)
    cols = max(round(math.sqrt(VIDEO_TARGET_PATCHES * aspect)), 1)
    up_rows, up_cols = rows + rows % MERGE, cols + cols % MERGE
    if up_rows * up_cols <= VIDEO_TARGET_PATCHES:
        rows, cols = up_rows, up_cols
    else:
        rows, cols = max(MERGE, rows - rows % MERGE), max(MERGE, cols - cols % MERGE)
    return rows * PATCH, cols * PATCH


def resize_rgb(image, width: int, height: int):
    from PIL import Image

    return image.resize((width, height), Image.Resampling.BICUBIC)


def resize_float(image, width: int, height: int):
    """Antialiased bicubic on float pixels, rounded once: within 0.03 levels
    of torch's interpolate(antialias=True), which Nemotron Omni's processor
    resizes with. Pillow's RGB path rounds between its passes, up to 4 levels
    off it."""
    from PIL import Image

    return Image.merge(
        "RGB",
        [
            channel.convert("F")
            .resize((width, height), Image.Resampling.BICUBIC)
            .point(lambda value: value + 0.5)
            .convert("L")  # Truncates and clamps: rounds half up.
            for channel in image.split()
        ],
    )


# Each family's resize rule (its ImageFormat's prepare): its target size, and
# how it resizes to it.
RESIZE_RULES = {
    "qwen": (smart_resize, resize_rgb),
    "nemotron": (nemotron_resize, resize_float),
}
# A JPEG marker that a segment's length follows, or EOI: 0xFF and a code from
# 0xC0 to 0xFE but RSTn and SOI. TEM, RSTn and SOI stand alone, and so does a
# reserved code (0x02 to 0xBF): libjpeg refuses one between segments, and at a
# restart in a scan passes over it to the next marker without reading a length.
_JPEG_SEGMENT = re.compile(rb"\xff[\xc0-\xcf\xd9-\xfe]")


def _jpeg_scans(payload: bytes) -> int:
    """The scans a JPEG's decoder reads, as libjpeg finds them: its SOS
    markers before its EOI, stepping over each segment by its length. An
    0xFF in a scan's entropy-coded data is stuffed with a zero, so the next
    marker ends it. Bytes inside a segment, such as an EXIF thumbnail's, and
    data after the image, such as a gain map or a motion photo's video, are
    not its scans."""
    scans = 0
    position = 2
    while marker := _JPEG_SEGMENT.search(payload, position):
        code = payload[marker.start() + 1]
        if code == 0xD9:
            break
        if code == 0xDA:
            scans += 1
        length = payload[marker.end() : marker.end() + 2]
        position = marker.end() + int.from_bytes(length, "big")
    return scans


def _open(payload: bytes, size: Callable[[int, int], tuple[int, int]]):
    """A payload's image, opened from its header and not yet decoded, and
    the height and width `size` gives its stored ones, once the work its
    decode asks for is bounded: by its scans if it is a JPEG, and by its
    pixels. A JPEG of more pixels than MAX_SOURCE_PIXELS decodes at the
    smallest of a half, a quarter or an eighth of its size that is still at
    least the one `size` gives (MAX_JPEG_SOURCE_PIXELS); that size is its
    own's, as for any image, so its grid is the same."""
    from PIL import Image

    jpeg = payload.startswith(b"\xff\xd8")
    scans = _jpeg_scans(payload) if jpeg else 0
    if scans > MAX_JPEG_SCANS:
        raise ImageError(UNPROCESSABLE)
    decoded = Image.open(io.BytesIO(payload), formats=IMAGE_FORMATS)
    pixels = decoded.height * decoded.width
    if pixels <= MAX_SOURCE_PIXELS:
        return decoded, size(decoded.height, decoded.width)
    # A multi-picture JPEG (MPO) decodes its first picture as a JPEG.
    if decoded.format not in ("JPEG", "MPO"):
        raise ImageError(
            f"source image exceeds the pixel limit: {pixels} pixels > "
            f"{MAX_SOURCE_PIXELS} for a {decoded.format} image, "
            f"{MAX_JPEG_SOURCE_PIXELS} for a JPEG"
        )
    if pixels > MAX_JPEG_SOURCE_PIXELS:
        raise ImageError(
            f"source image exceeds the pixel limit: {pixels} pixels > "
            f"{MAX_JPEG_SOURCE_PIXELS} for a JPEG image"
        )
    # Its decoder passes over no more blocks than one's at MAX_SOURCE_PIXELS
    # and MAX_JPEG_SCANS: 50 scans at MAX_JPEG_SOURCE_PIXELS, more than the 18
    # of libjpeg's default progressive scripts.
    if scans * pixels > MAX_JPEG_SCANS * MAX_SOURCE_PIXELS:
        raise ImageError(UNPROCESSABLE)
    height, width = size(decoded.height, decoded.width)
    decoded.draft("RGB", (width, height))
    # Pillow decodes a JPEG it cannot draft at its full size.
    if decoded.height * decoded.width > MAX_SOURCE_PIXELS:
        raise ImageError(UNPROCESSABLE)
    return decoded, (height, width)


def _upright(decoded):
    """Turns a decoded image upright in place and reports whether its sides
    swapped. Cameras store the sensor's orientation and an EXIF tag that
    turns it upright for display; show the model the upright one. The tag
    tells whether the sides swap (orientations 5 to 8), not the decoded
    size: a JPEG decoded reduced (_open) can be square where its own sides,
    which its size is taken from, are not."""
    from PIL import ExifTags, ImageOps

    stored = decoded.size
    try:
        decoded.load()
        orientation = decoded.getexif().get(ExifTags.Base.Orientation)
        ImageOps.exif_transpose(decoded, in_place=True)
    except Exception:
        # A malformed tag leaves the stored orientation.
        return decoded.size != stored
    return orientation in (5, 6, 7, 8)


def digest(grid_height, grid_width, pixels, content=None):
    """The 128-bit digest of a grid's pixels and, for an image padded to it,
    its own pixels' height and width, which the encoder pads past."""
    head = struct.pack("<II", grid_height, grid_width)
    if content is not None:
        head += struct.pack("<II", *content)
    digest = hashlib.sha256(head + pixels)
    return struct.unpack_from("<QQ", digest.digest())


def prepare(
    payload: bytes, max_pixels: int = MAX_PIXELS, rule: str = "qwen"
) -> PreparedImage:
    """Decode, convert to RGB, resize into the grid, and digest the pixels."""
    from PIL import Image

    target, resize = RESIZE_RULES[rule]
    try:
        decoded, (height, width) = _open(
            payload, lambda height, width: target(height, width, max_pixels)
        )
        with decoded:
            if _upright(decoded):
                height, width = width, height
            if decoded.has_transparency_data:
                # Composite onto white as Qwen's preprocessing does: transparent
                # pixels usually store black, which hides dark content.
                rgba = decoded.convert("RGBA")
                image = Image.new("RGB", rgba.size, (255, 255, 255))
                image.paste(rgba, mask=rgba)
            else:
                image = decoded.convert("RGB")
            if (image.height, image.width) != (height, width):
                image = resize(image, width, height)
            pixels = image.tobytes()
    except ImageError:
        raise
    except Exception as error:
        raise ImageError(UNPROCESSABLE) from error
    grid_height, grid_width = height // PATCH, width // PATCH
    digest_lo, digest_hi = digest(grid_height, grid_width, pixels)
    return PreparedImage(grid_height, grid_width, pixels, digest_lo, digest_hi)


@dataclass(frozen=True, slots=True)
class PreparedVideo:
    """A video's tubelets, each one image of two frames, and the label the
    processor writes before each."""

    tubelets: tuple[PreparedImage, ...]
    labels: tuple[str, ...]


def _frame_labels(indices, source_fps):
    """Nemotron Omni's processor's: each tubelet's frames by number and
    time, the time truncated to whole milliseconds of a frame first."""
    frame_ms = int(1000.0 / source_fps)
    labels = []
    for start in range(0, len(indices), VIDEO_TUBELET):
        parts = [
            f"{'frame' if index > start else 'Frame'} {index + 1} sampled at "
            f"{int(indices[index]) * frame_ms / 1000.0:.2f} seconds"
            for index in range(start, min(start + VIDEO_TUBELET, len(indices)))
        ]
        labels.append(" and ".join(parts) + ": ")
    return tuple(labels)


def _video_timeout(seconds: float) -> ImageError:
    return ImageError(
        f"video took longer than {seconds:g} seconds to decode; "
        "send a shorter or lower-resolution clip"
    )


def prepare_video(
    payload: bytes, decoder: str, fps: float, max_frames: int, seconds: float
) -> PreparedVideo:
    """Decode a video in a disposable `decoder` process (splash video-frames),
    resize its sampled frames as the processor does and pair them into
    tubelets, the last frame repeated where their count is odd."""
    from PIL import Image

    deadline = time.monotonic() + seconds
    # AVFoundation reads the container by its extension; .mp4 also opens a
    # QuickTime movie.
    with tempfile.NamedTemporaryFile(suffix=".mp4") as source:
        source.write(payload)
        source.flush()
        process = subprocess.Popen(
            [decoder, "video-frames", source.name, repr(fps), str(max_frames)],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )
        # The pipe blocks; a timer ends a decoder that outlives its time.
        expired = threading.Event()
        timer = threading.Timer(seconds, lambda: (expired.set(), process.kill()))
        timer.start()
        try:
            header = json.loads(process.stdout.readline(4096) or b"null")
            if not isinstance(header, dict):
                raise ImageError(
                    "video could not be decoded; MP4 and QuickTime are supported"
                )
            width, height = header["width"], header["height"]
            indices, source_fps = header["indices"], header["fps"]
            if not (
                0 < width * height <= MAX_SOURCE_PIXELS
                and 0 < len(indices) <= max_frames
                and source_fps > 0
            ):
                raise ImageError("video exceeds the decoder's limits")
            grid = video_resize(height, width)
            frames = []
            for _ in indices:
                raw = process.stdout.read(width * height * 3)
                if len(raw) != width * height * 3:
                    raise ImageError("video could not be decoded")
                frame = Image.frombytes("RGB", (width, height), raw)
                if (height, width) != grid:
                    frame = resize_float(frame, grid[1], grid[0])
                frames.append(frame.tobytes())
            if process.wait() != 0:
                raise ImageError("video could not be decoded")
        except (KeyError, TypeError, ValueError) as error:
            # A killed decoder's output ends early: say why.
            if expired.is_set():
                raise _video_timeout(seconds) from error
            if isinstance(error, ImageError):
                raise
            raise ImageError("video could not be decoded") from error
        finally:
            timer.cancel()
            if process.poll() is None:
                process.kill()
            process.wait()
            process.stdout.close()
        if expired.is_set() or time.monotonic() > deadline:
            raise _video_timeout(seconds)
    if len(frames) % VIDEO_TUBELET:
        frames.append(frames[-1])
    grid_height, grid_width = grid[0] // PATCH, grid[1] // PATCH
    tubelets = []
    for start in range(0, len(frames), VIDEO_TUBELET):
        pixels = b"".join(frames[start : start + VIDEO_TUBELET])
        digest = hashlib.sha256(
            struct.pack("<III", grid_height, grid_width, VIDEO_TUBELET) + pixels
        )
        digest_lo, digest_hi = struct.unpack_from("<QQ", digest.digest())
        tubelets.append(
            PreparedImage(
                grid_height,
                grid_width,
                pixels,
                digest_lo,
                digest_hi,
                frames=VIDEO_TUBELET,
            )
        )
    return PreparedVideo(tuple(tubelets), _frame_labels(indices, source_fps))


def inkling_size(height: int, width: int, max_pixels: int) -> tuple[int, int]:
    """The size Inkling's preprocessing gives an image: its own, which it
    pads to whole 40-pixel tokens, unless those exceed the patch budget the
    serving cap gives (max_patches, the encoder's bound, in Qwen's 16-pixel
    patches; at the default, 4,096 of Inkling's tokens, llama.cpp's budget).
    Then its sides are scaled alike, a pixel each at least, to the largest
    size whose padded tokens fit the budget: its aspect ratio stays within a
    pixel's rounding, and the padding takes up the rest. The reference
    processor never resizes."""
    if height <= 0 or width <= 0:
        raise ImageError("image dimensions must be positive")
    if not MIN_PIXELS <= max_pixels <= MAX_PIXELS:
        raise ImageError("invalid image pixel budget")
    tokens = max_patches(max_pixels) // (MERGE * MERGE)

    def fits(first, second):
        return (
            math.ceil(first / INKLING_FACTOR) * math.ceil(second / INKLING_FACTOR)
            <= tokens
        )

    if fits(height, width):
        return height, width
    longer, shorter = max(height, width), min(height, width)

    def scaled(side):
        """The shorter side, scaled as the longer one is to side."""
        return max(1, (shorter * side + longer // 2) // longer)

    # The tokens grow with the longer side, so a bisection finds the largest
    # that fits; one pixel always does.
    low, high = 1, longer
    while low < high:
        middle = (low + high + 1) // 2
        if fits(middle, scaled(middle)):
            low = middle
        else:
            high = middle - 1
    return (low, scaled(low)) if height >= width else (scaled(low), low)


def composite_on_checkerboard(rgba):
    """An RGBA image as RGB over Inkling's checkerboard, in integers as its
    processor rounds them: (rgb a + grey (255 - a) + 127) // 255, the grey
    204 where the 8-pixel squares' row and column sum to an even number, 153
    elsewhere. A band of rows at a time, of about a megapixel, so an image
    of the source limit costs about its own pixels' memory again."""
    import numpy as np
    from PIL import Image

    values = np.asarray(rgba)
    height, width = values.shape[:2]
    composite = np.empty((height, width, 3), np.uint8)
    columns = (np.arange(width) // CHECKERBOARD)[None, :]
    band = max(1, (1 << 20) // width)
    for top in range(0, height, band):
        rows = (np.arange(top, min(top + band, height)) // CHECKERBOARD)[:, None]
        grey = np.where((rows + columns) % 2 == 0, *CHECKERBOARD_GREYS)
        grey = grey.astype(np.uint32)[..., None]
        part = values[top : top + band].astype(np.uint32)
        alpha = part[..., 3:]
        composite[top : top + band] = (
            part[..., :3] * alpha + grey * (255 - alpha) + 127
        ) // 255
    return Image.fromarray(composite, "RGB")


def prepare_inkling(payload: bytes, max_pixels: int = MAX_PIXELS) -> PreparedImage:
    """Decode an image as Inkling 2's processor prepares it: upright, RGB (a
    transparent one composited onto its checkerboard), at its own size
    (inkling_size), padded right and bottom with zeros to whole 40-pixel
    tokens of 2x2 patches of 20 pixels, and digest the pixels with its own
    size. The reference pads with -1 on the 0-255 scale, which no uint8
    holds: the frame's padding is zero, and the encoder, which the span's
    content size tells where the image ends, takes it as -1."""
    from PIL import Image

    try:
        # The size is its stored sides', swapped if it turns: inkling_size
        # swaps with its sides.
        decoded, (height, width) = _open(
            payload, lambda height, width: inkling_size(height, width, max_pixels)
        )
        with decoded:
            if _upright(decoded):
                height, width = width, height
            # A transparent image is resized first, its alpha premultiplied,
            # so its checkerboard keeps 8-pixel squares at any size.
            transparent = decoded.has_transparency_data
            image = decoded.convert("RGBA" if transparent else "RGB")
            if (image.height, image.width) != (height, width):
                image = image.resize((width, height), Image.Resampling.BILINEAR)
            if transparent:
                image = composite_on_checkerboard(image)
            grid_height = math.ceil(height / INKLING_FACTOR) * MERGE
            grid_width = math.ceil(width / INKLING_FACTOR) * MERGE
            canvas = Image.new(
                "RGB", (grid_width * INKLING_PATCH, grid_height * INKLING_PATCH)
            )
            canvas.paste(image, (0, 0))
            pixels = canvas.tobytes()
    except ImageError:
        raise
    except Exception as error:
        raise ImageError(UNPROCESSABLE) from error
    digest_lo, digest_hi = digest(grid_height, grid_width, pixels, (height, width))
    return PreparedImage(
        grid_height,
        grid_width,
        pixels,
        digest_lo,
        digest_hi,
        INKLING_PATCH,
        height,
        width,
    )


def nearest_grid(height: int, width: int, side: int, cells: int):
    """The grid of `side`-pixel cells Muse Glimmer's preprocessing resizes a
    picture of height x width into (smart_resize of its reference image and
    video processors, its arithmetic as written there): as many cells as the
    picture holds, or where those exceed `cells`, as many as `cells` holds
    at its aspect ratio; of the grids a cell under or over that on either
    side, within `cells`, the one whose ratio is nearest the picture's. Where
    two are as near, as for every square between two sizes, it is the first
    as a set of the four lists them, the reference's own choice, which the
    expression below keeps by being the reference's. Its rows and columns;
    None for a strip so narrow that even one row of cells exceeds `cells`,
    which the reference would hand its tower over the limit."""
    rows, columns = height / side, width / side
    ratio = columns / rows
    if rows * columns > cells:
        rows = (cells / ratio) ** 0.5
        columns = rows * ratio
    grids = list(
        set(
            itertools.product(
                [math.floor(rows), math.ceil(rows)],
                [math.floor(columns), math.ceil(columns)],
            )
        )
    )
    grids = [grid for grid in grids if min(grid) >= 1 and grid[0] * grid[1] <= cells]
    if not grids:
        return None
    return min(grids, key=lambda grid: abs(grid[0] / grid[1] - height / width))


def muse_size(height: int, width: int, max_pixels: int) -> tuple[int, int]:
    """The size Muse Glimmer's preprocessing gives an image (nearest_grid):
    whole 28-pixel tokens within the token budget. The budget is the serving
    cap's (max_patches, in Qwen's 16-pixel patches): at the default 4,096
    tokens, max_image_tokens of the release's processor_config.json. A strip
    so narrow that even one row of tokens exceeds the budget is refused."""
    if height <= 0 or width <= 0:
        raise ImageError("image dimensions must be positive")
    if not MIN_PIXELS <= max_pixels <= MAX_PIXELS:
        raise ImageError("invalid image pixel budget")
    tokens = max_patches(max_pixels) // (MERGE * MERGE)
    grid = nearest_grid(height, width, MUSE_FACTOR, tokens)
    if grid is None:
        raise ImageError(
            f"image is too narrow: one row of {MUSE_FACTOR}-pixel tokens along "
            f"it exceeds the limit of {tokens} tokens an image"
        )
    rows, columns = grid
    return rows * MUSE_FACTOR, columns * MUSE_FACTOR


def prepare_muse(payload: bytes, max_pixels: int = MAX_PIXELS) -> PreparedImage:
    """Decode an image as Muse Glimmer's processor prepares it: upright, RGB
    as its mode converts (the processor composites nothing: a transparent
    pixel shows the colour it stores), resized into its grid (muse_size)
    with the Lanczos filter the processor names, in 2x2 patches of 14
    pixels, and digest the pixels."""
    from PIL import Image

    stored = []

    def size(height, width):
        """The size of its stored sides or of those turned, the larger on
        each side: the grid nearest a shape is not always its transpose's
        transposed, and a JPEG decoded reduced (_open) stays at least the
        size it has upright, which its tag tells only once it is decoded."""
        stored[:] = height, width
        sizes = (
            muse_size(height, width, max_pixels),
            muse_size(width, height, max_pixels)[::-1],
        )
        return tuple(map(max, *sizes))

    try:
        decoded, _ = _open(payload, size)
        with decoded:
            if _upright(decoded):
                stored.reverse()
            height, width = muse_size(*stored, max_pixels)
            image = decoded.convert("RGB")
            if (image.height, image.width) != (height, width):
                image = image.resize((width, height), Image.Resampling.LANCZOS)
            pixels = image.tobytes()
    except ImageError:
        raise
    except Exception as error:
        raise ImageError(UNPROCESSABLE) from error
    grid_height, grid_width = height // MUSE_PATCH, width // MUSE_PATCH
    digest_lo, digest_hi = digest(grid_height, grid_width, pixels)
    return PreparedImage(
        grid_height, grid_width, pixels, digest_lo, digest_hi, MUSE_PATCH
    )


@dataclass(frozen=True)
class ImageFormat:
    """How a family's vision tower takes an image: the side of its grid's
    patches in pixels (the engine's ImageSpan counts them), the preparation
    of a payload within a pixel cap, whether a checkpoint may leave its
    processor's configuration out (defaulted): Inkling2ImageProcessor's is its
    class's defaults alone, which an MLX conversion does not save, while a
    Qwen processor's sizes are its checkpoint's; and the temporal slots of a
    patch, which an image's one frame fills (temporal_patch_size of its
    processor's configuration, which states none for a tower of one)."""

    name: str
    patch: int
    prepare: Callable[[bytes, int], PreparedImage]
    defaulted: bool = False
    temporal_patch: int = 1


QWEN_IMAGES = ImageFormat("qwen", PATCH, prepare, temporal_patch=2)
# Nemotron Omni's processor (Nemotron 3.5 Bolt and Super): RADIO's 16-pixel
# patches at its own target size (nemotron_resize), resized as torch does.
NEMOTRON_IMAGES = ImageFormat(
    "nemotron", PATCH, functools.partial(prepare, rule="nemotron")
)
INKLING_IMAGES = ImageFormat("inkling", INKLING_PATCH, prepare_inkling, defaulted=True)
MUSE_IMAGES = ImageFormat("muse", MUSE_PATCH, prepare_muse, temporal_patch=2)


class ImageCache:
    """Byte-budgeted LRU of prepared images keyed by the raw image bytes, and
    the descriptions of more of them: an image as prepared but without its
    pixels, which a request takes (describe)."""

    # Cached prepared images.
    BUDGET_BYTES = 256 * 1024 * 1024
    # The images it describes without their pixels, a few hundred bytes each;
    # a video's description counts its tubelets.
    DESCRIPTIONS = 4096
    # Decoded videos generation requests hold from their preparation to their
    # first token (VideoPins), beyond those the cache keeps: past it a video
    # is not held, and decodes again if the cache let it go.
    PIN_BUDGET_BYTES = 512 * 1024 * 1024

    def __init__(self, preparation=prepare):
        # The served family's preparation (ImageFormat.prepare).
        self._prepare = preparation
        self._lock = threading.Lock()
        self._entries = LRUCache(self.BUDGET_BYTES)
        self._descriptions = LRUCache(self.DESCRIPTIONS, self.DESCRIPTIONS)
        self.pinned_bytes = 0

    @staticmethod
    def key(payload: bytes, max_pixels: int) -> bytes:
        """What the cache keeps the image of `payload` prepared within
        `max_pixels` by."""
        return hashlib.sha256(struct.pack("<I", max_pixels) + payload).digest()

    def prepare(self, payload: bytes, max_pixels: int, key=None) -> PreparedImage:
        """The image of `payload` prepared within `max_pixels`; `key` is its
        key, where the caller has it."""
        key = key or self.key(payload, max_pixels)
        with self._lock:
            prepared = self._entries.get(key)
        if prepared is None:
            prepared = self._prepare(payload, max_pixels)
            with self._lock:
                self._entries.put(key, prepared, len(prepared.pixels))
        with self._lock:
            if self._descriptions.get(key) is None:
                self._descriptions.put(key, replace(prepared, pixels=b""), 1)
        return prepared

    @staticmethod
    def video_key(payload: bytes, fps: float, max_frames: int) -> bytes:
        """What the cache keeps the video of `payload`, sampled so, by."""
        return hashlib.sha256(
            struct.pack("<dI", fps, max_frames) + b"video\0" + payload
        ).digest()

    def describe_video(
        self,
        payload: bytes,
        decoder: str,
        fps: float,
        max_frames: int,
        seconds: float,
        key: bytes | None = None,
    ) -> tuple[PreparedVideo, PreparedVideo | None]:
        """The video of `payload` without its pixels, and the video with
        them where the cache holds it or decoded it for this: one resent in a
        conversation's history decodes no more."""
        key = key or self.video_key(payload, fps, max_frames)
        with self._lock:
            described = self._descriptions.get(key)
            if described is not None:
                return described, self._entries.get(key)
        prepared = self.prepare_video(payload, decoder, fps, max_frames, seconds, key)
        described = PreparedVideo(
            tuple(replace(tubelet, pixels=b"") for tubelet in prepared.tubelets),
            prepared.labels,
        )
        with self._lock:
            self._descriptions.put(
                key, described, min(len(described.tubelets), self.DESCRIPTIONS)
            )
        return described, prepared

    def prepare_video(
        self,
        payload: bytes,
        decoder: str,
        fps: float,
        max_frames: int,
        seconds: float,
        key: bytes | None = None,
    ) -> PreparedVideo:
        """A video resent in a conversation's history decodes once."""
        key = key or self.video_key(payload, fps, max_frames)
        with self._lock:
            cached = self._entries.get(key)
        if cached is not None:
            return cached
        prepared = prepare_video(payload, decoder, fps, max_frames, seconds)
        size = sum(len(tubelet.pixels) for tubelet in prepared.tubelets)
        with self._lock:
            # A request that decoded it meanwhile keeps the one copy.
            cached = self._entries.get(key)
            if cached is not None:
                return cached
            self._entries.put(key, prepared, size)
        return prepared

    def cached_video(self, key: bytes) -> PreparedVideo | None:
        with self._lock:
            return self._entries.get(key)

    def describe(self, payload: bytes, max_pixels: int) -> PreparedImage:
        """The image of `payload` prepared within `max_pixels`, without its
        pixels (empty): prepared only where the cache does not remember it,
        which it does longer than its pixels."""
        key = self.key(payload, max_pixels)
        with self._lock:
            described = self._descriptions.get(key)
        return described or replace(self.prepare(payload, max_pixels, key), pixels=b"")

    def stats(self) -> dict:
        with self._lock:
            return {
                "entries": len(self._entries),
                "bytes": self._entries.bytes,
                "budget_bytes": self._entries.budget_bytes,
                "pinned_bytes": self.pinned_bytes,
                "pin_budget_bytes": self.PIN_BUDGET_BYTES,
            }


class VideoPins:
    """The decoded videos one generation request holds, by the cache's key,
    within the cache's pin budget, so that the engine's asking for their
    pixels decodes none the cache let go meanwhile (several long videos
    outgrow it). Released once, at the request's first token or its end:
    a later ask decodes again what the cache let go. The budget counts the
    videos it holds, not a copy a pixel worker still joins."""

    def __init__(self, cache: ImageCache):
        self._cache = cache
        self._videos = {}
        self._bytes = 0
        self._released = False

    def get(self, key: bytes) -> PreparedVideo | None:
        with self._cache._lock:
            return self._videos.get(key)

    def add(self, key: bytes, video: PreparedVideo) -> None:
        """Hold `video` unless released, held already, or past the budget."""
        size = sum(len(tubelet.pixels) for tubelet in video.tubelets)
        cache = self._cache
        with cache._lock:
            if (
                self._released
                or key in self._videos
                or cache.pinned_bytes + size > cache.PIN_BUDGET_BYTES
            ):
                return
            self._videos[key] = video
            self._bytes += size
            cache.pinned_bytes += size

    def release(self) -> None:
        """Let the videos go and return their budget; once. Their pixels
        are freed past the cache's lock."""
        with self._cache._lock:
            if self._released:
                return
            self._released = True
            self._cache.pinned_bytes -= self._bytes
            self._bytes = 0
            videos, self._videos = self._videos, {}
        del videos
