"""Decodes images into patch-aligned uint8 RGB, as each family's tower takes them."""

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
from contextlib import contextmanager
from dataclasses import dataclass, replace
from functools import partial

from .lru import LRUCache

PATCH = 16
MERGE = 2
FACTOR = PATCH * MERGE
INKLING_PATCH = 20
INKLING_FACTOR = INKLING_PATCH * MERGE
MUSE_PATCH = 14
MUSE_FACTOR = MUSE_PATCH * MERGE
PIXTRAL_PATCH = 14
PIXTRAL_FACTOR = PIXTRAL_PATCH * MERGE
# The longer side of the largest image, a larger one's once it is resized.
PIXTRAL_SIDE = 1540
# The normalization of its pixels, which the engine applies.
PIXTRAL_MEAN = (0.48145466, 0.4578275, 0.40821073)
PIXTRAL_STD = (0.26862954, 0.26130258, 0.27577711)
# The checkerboard Inkling's preprocessing composites a transparent image onto.
CHECKERBOARD = 8
CHECKERBOARD_GREYS = (204, 153)
# Qwen3-VL's shortest_edge floor.
MIN_PIXELS = 65_536
# 16,384 patches, the protocol's per-image ceiling.
MAX_PIXELS = 4_194_304
# The longer side over the shorter, at most (Qwen2-VL's smart resize).
MAX_ASPECT = 200
# Bounds the work of a full-resolution decode, whatever the resized budget.
MAX_SOURCE_PIXELS = 64 * 1024 * 1024
# A JPEG past this decodes reduced, though its decoder still visits every block.
MAX_FULL_JPEG_PIXELS = MAX_SOURCE_PIXELS // 2
# Each scan visits every block, however few bytes it holds: pixels bound only one.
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


# Anthropic's words, on which Claude Code replaces the image instead of failing.
UNPROCESSABLE = "Could not process image"


@dataclass(frozen=True, slots=True)
class PreparedImage:
    grid_height: int
    grid_width: int
    pixels: bytes
    digest_lo: int
    digest_hi: int
    # The side of a grid patch in pixels.
    patch: int = PATCH
    # The image's own size before its padding; zero, the whole grid.
    content_height: int = 0
    content_width: int = 0
    # The grids its pixels hold back to back, a temporal group's for a video.
    frames: int = 1
    # The side of the square of merged cells the tower averages into one token.
    pool: int = 1
    # Whether the format's image_break stands between two rows of tokens.
    row_breaks: bool = False

    @property
    def tokens(self) -> int:
        """Language tokens the image occupies."""
        side = MERGE * self.pool
        rows = self.grid_height // side
        return rows * (self.grid_width // side) + (rows - 1) * self.row_breaks

    def placeholders(self, pad: int, separator: int | None) -> list[int]:
        """Those tokens in a prompt, separator between two rows."""
        if not self.row_breaks:
            return [pad] * self.tokens
        row = [pad] * (self.grid_width // (MERGE * self.pool))
        return row + ([separator] + row) * (self.grid_height // (MERGE * self.pool) - 1)


# Taken beside the standard alphabet: whitespace and the URL-safe characters.
_BASE64_ALPHABET = bytes.maketrans(b"-_", b"+/")
_BASE64_WHITESPACE = b" \t\n\r"


def data_url_header(url: str) -> tuple[str, int]:
    """The header and payload offset, without copying the base64 text."""
    end = url.find(",")
    return (url[:end], end + 1) if end >= 0 else (url, len(url))


def decode_base64(encoded: str, start: int = 0) -> bytes:
    """Decodes base64, standard or URL-safe, wrapped or not, padded or not."""
    text = encoded[start:].encode("ascii")
    # Avoid a second full-size copy of an ordinary data URL's payload.
    if any(char in text for char in b"-_" + _BASE64_WHITESPACE):
        text = text.translate(_BASE64_ALPHABET, _BASE64_WHITESPACE)
    text += b"=" * (-len(text) % 4)
    return base64.b64decode(text, validate=True)


def base64_limit(size: int) -> int:
    """The longest base64 text of `size` bytes: padded, and wrapped at 76 columns."""
    characters = 4 * ((size + 2) // 3)
    return characters + 2 * ((characters + 75) // 76)


def decode_data_url(url, kind="image", limit=MAX_IMAGE_BYTES) -> bytes:
    if not isinstance(url, str) or not url.startswith("data:"):
        raise ImageError(f"only data: {kind} URLs are supported")
    header, start = data_url_header(url)
    if ";base64" not in header:
        raise ImageError(f"{kind} data URLs must be base64-encoded")
    if len(url) - start > base64_limit(limit):
        raise ImageError(f"{kind} exceeds the size limit")
    try:
        raw = decode_base64(url, start)
    except (ValueError, TypeError) as error:
        raise ImageError(f"{kind} data URL is not valid base64") from error
    if len(raw) > limit:
        raise ImageError(f"{kind} exceeds the size limit")
    return raw


def max_patches(max_pixels: int) -> int:
    """The most patches within max_pixels: a multiple of 4, as sides are merge units."""
    return max_pixels // (PATCH * PATCH) // 4 * 4


def smart_resize(height: int, width: int, max_pixels: int) -> tuple[int, int]:
    """Qwen2-VL's smart resize: merge-aligned sides within the pixel budget."""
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
    # Upscaling to the minimum can overshoot a small cap, which takes precedence.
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
    """The SOS markers before a JPEG's EOI, stepping over each segment by its length."""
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
    """The image, and what `size` gives its stored sides, asked before any decoding."""
    from PIL import Image

    jpeg = payload.startswith(b"\xff\xd8")
    scans = _jpeg_scans(payload) if jpeg else 0
    if scans > MAX_JPEG_SCANS:
        raise ImageError(UNPROCESSABLE)
    decoded = Image.open(io.BytesIO(payload), formats=IMAGE_FORMATS)
    pixels = decoded.height * decoded.width
    if pixels > MAX_SOURCE_PIXELS:
        raise ImageError(
            f"source image exceeds the pixel limit: {pixels} pixels > "
            f"{MAX_SOURCE_PIXELS}"
        )
    height, width = size(decoded.height, decoded.width)
    if jpeg and pixels > MAX_FULL_JPEG_PIXELS:
        # The blocks visited are bounded, not the scans or the pixels alone.
        if scans * pixels > MAX_JPEG_SCANS * MAX_FULL_JPEG_PIXELS:
            raise ImageError(UNPROCESSABLE)
        decoded.draft("RGB", (width, height))
    elif decoded.mode == "I;16":
        # Pillow's conversion cuts 16-bit gray off at 255 instead of scaling it.
        decoded = decoded.point(lambda value: value / 256)
    return decoded, (height, width)


def _upright(decoded):
    """Turns an image upright in place; whether its sides swapped, by its EXIF tag."""
    from PIL import ExifTags, ImageOps

    stored = decoded.size
    # Outside the try: Pillow raises a decode error only once.
    decoded.load()
    try:
        orientation = decoded.getexif().get(ExifTags.Base.Orientation)
        ImageOps.exif_transpose(decoded, in_place=True)
    except Exception:
        # A malformed tag leaves the stored orientation.
        return decoded.size != stored
    return orientation in (5, 6, 7, 8)


@contextmanager
def _decoding(payload, size):
    """The image upright, the height and width that `size` gives it, and whether it was
    turned. Whatever else fails in the block is UNPROCESSABLE."""
    try:
        decoded, sides = _open(payload, size)
        with decoded:
            turned = _upright(decoded)
            yield decoded, *(reversed(sides) if turned else sides), turned
    except ImageError:
        raise
    except Exception as error:
        raise ImageError(UNPROCESSABLE) from error


def digest(grid_height, grid_width, pixels, content=None):
    """The 128-bit digest of a grid's pixels and, for a padded image, its own size."""
    head = struct.pack("<II", grid_height, grid_width)
    if content is not None:
        head += struct.pack("<II", *content)
    digest = hashlib.sha256(head)
    digest.update(pixels)
    return struct.unpack_from("<QQ", digest.digest())


def _on_white(decoded):
    """An image in RGB, a transparent one composited: its hidden pixels usually store black."""
    from PIL import Image

    if not decoded.has_transparency_data:
        # To convert an image in RGB would copy it.
        return decoded if decoded.mode == "RGB" else decoded.convert("RGB")
    rgba = decoded.convert("RGBA")
    image = Image.new("RGB", rgba.size, (255, 255, 255))
    image.paste(rgba, mask=rgba)
    return image


def prepare(
    payload: bytes, max_pixels: int = MAX_PIXELS, rule: str = "qwen"
) -> PreparedImage:
    """Decode, convert to RGB, resize into the grid, and digest the pixels."""
    target, resize = RESIZE_RULES[rule]

    def size(height, width):
        return target(height, width, max_pixels)

    with _decoding(payload, size) as (decoded, height, width, _):
        image = _on_white(decoded)
        if (image.height, image.width) != (height, width):
            image = resize(image, width, height)
        pixels = image.tobytes()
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
    """The image's own size, scaled down only if its padded tokens exceed the budget."""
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

    # The tokens grow with the longer side: bisect for the largest that fits.
    low, high = 1, longer
    while low < high:
        middle = (low + high + 1) // 2
        if fits(middle, scaled(middle)):
            low = middle
        else:
            high = middle - 1
    return (low, scaled(low)) if height >= width else (scaled(low), low)


def composite_on_checkerboard(rgba):
    """An RGBA image over Inkling's checkerboard, rounded as its processor does."""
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
    """An image as Inkling 2 takes it; the encoder reads its zero padding as -1."""
    from PIL import Image

    size = partial(inkling_size, max_pixels=max_pixels)
    with _decoding(payload, size) as (decoded, height, width, _):
        # Resized before it is composited, so that the squares keep their 8 pixels.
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
    """Muse's smart_resize in rows and columns; None if one row exceeds `cells`."""
    # Ties go by the set's order, as in the reference: keep its expression.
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
    """The size in whole 28-pixel tokens within the token budget."""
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
    """An image as Muse Glimmer takes it; transparent pixels show their colour."""
    from PIL import Image

    stored = []

    def size(height, width):
        """The larger of the stored and the turned sides' grids, on each side."""
        stored[:] = height, width
        sizes = (
            muse_size(height, width, max_pixels),
            muse_size(width, height, max_pixels)[::-1],
        )
        return tuple(map(max, *sizes))

    with _decoding(payload, size) as (decoded, _, _, turned):
        height, width = muse_size(*(reversed(stored) if turned else stored), max_pixels)
        image = decoded.convert("RGB")
        if (image.height, image.width) != (height, width):
            image = image.resize((width, height), Image.Resampling.LANCZOS)
        pixels = image.tobytes()
    grid_height, grid_width = height // MUSE_PATCH, width // MUSE_PATCH
    digest_lo, digest_hi = digest(grid_height, grid_width, pixels)
    return PreparedImage(
        grid_height, grid_width, pixels, digest_lo, digest_hi, MUSE_PATCH
    )


def pixtral_size(height: int, width: int, max_pixels: int) -> tuple[int, int]:
    """The size in whole 28-pixel tokens that cover the image, its longer side at most
    PIXTRAL_SIDE, or less where the tokens would exceed the budget."""
    tokens = max_patches(max_pixels) // (MERGE * MERGE)
    for side in range(PIXTRAL_SIDE, 0, -PIXTRAL_FACTOR):
        ratio = max(height, width) / side
        if ratio > 1:
            sides = [max(round(edge / ratio), 1) for edge in (height, width)]
        else:
            sides = [height, width]
        rows, columns = (math.ceil(edge / PIXTRAL_FACTOR) for edge in sides)
        if rows * columns <= tokens:
            break
    return rows * PIXTRAL_FACTOR, columns * PIXTRAL_FACTOR


def average_rows(values, size: int):
    """values, uint8 or float32, resampled to `size` rows, each the mean of the part of
    the rows it covers, as OpenCV's INTER_AREA."""
    import numpy as np

    source = len(values)
    # Where each new row begins: a row of values, and how far into it.
    first, past = np.divmod(np.arange(size + 1) * source, size)
    share = (past / size).astype(np.float32).reshape(-1, *[1] * (values.ndim - 1))
    cut = values[np.minimum(first, source - 1)] * share
    sums = np.add.reduceat(values, first[:-1], axis=0, dtype=np.float32)
    # reduceat gives a run of no rows its first one.
    sums[first[1:] == first[:-1]] = 0
    return (sums + cut[1:] - cut[:-1]) * np.float32(size / source)


def average(values, height: int, width: int):
    """values resampled to a size, the longer side first: the shorter one may grow, at
    the length that the longer one then has."""
    import numpy as np

    if values.shape[1] > values.shape[0]:
        return average(values.swapaxes(0, 1), width, height).swapaxes(0, 1)
    # In strips, as numpy sums bytes from a copy of them all in floats.
    strips = np.array_split(values, values.shape[1] // 256 + 1, axis=1)
    columns = np.hstack([average_rows(strip, height) for strip in strips])
    return average_rows(columns.swapaxes(0, 1), width).swapaxes(0, 1)


def prepare_pixtral(payload: bytes, max_pixels: int = MAX_PIXELS) -> PreparedImage:
    """An image as mistral-common 2 prepares it for Mistral 5, rounded to 8 bits."""
    import numpy as np

    size = partial(pixtral_size, max_pixels=max_pixels)
    with _decoding(payload, size) as (decoded, height, width, _):
        values = np.asarray(_on_white(decoded))
        if values.shape[:2] != (height, width):
            values = np.rint(average(values, height, width))
        pixels = values.astype(np.uint8).tobytes()
    grid_height, grid_width = height // PIXTRAL_PATCH, width // PIXTRAL_PATCH
    digest_lo, digest_hi = digest(grid_height, grid_width, pixels)
    return PreparedImage(
        grid_height,
        grid_width,
        pixels,
        digest_lo,
        digest_hi,
        PIXTRAL_PATCH,
        row_breaks=True,
    )


@dataclass(frozen=True)
class ImageFormat:
    """How a tower takes images; `defaulted`: its processor's config may be missing."""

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
PIXTRAL_IMAGES = ImageFormat("pixtral", PIXTRAL_PATCH, prepare_pixtral)


class ImageCache:
    """Byte-budgeted LRU of prepared images, and descriptions of more without pixels, by
    the text of their data URLs: a known image is not decoded to find it."""

    BUDGET_BYTES = 256 * 1024 * 1024
    # The images it describes without their pixels, a few hundred bytes each;
    # a video's description counts its tubelets.
    DESCRIPTIONS = 4096
    # Decoded videos generation requests hold from their preparation to their
    # first token (VideoPins), beyond those the cache keeps: past it a video
    # is not held, and decodes again if the cache let it go.
    PIN_BUDGET_BYTES = 512 * 1024 * 1024

    def __init__(self, preparation=prepare, max_pixels=MAX_PIXELS):
        self._prepare = preparation
        self._max_pixels = max_pixels
        self._lock = threading.Lock()
        self._entries = LRUCache(self.BUDGET_BYTES)
        self._descriptions = LRUCache(self.DESCRIPTIONS)
        self.pinned_bytes = 0

    @staticmethod
    def key(url: str) -> bytes:
        return hashlib.sha256(url.encode("utf-8", "surrogatepass")).digest()

    def prepare(self, url: str, key=None) -> PreparedImage:
        key = key or self.key(url)
        with self._lock:
            prepared = self._entries.get(key)
        prepared = prepared or self._prepare(decode_data_url(url), self._max_pixels)
        with self._lock:
            self._entries.put(key, prepared, len(prepared.pixels))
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

    def describe(self, url: str) -> PreparedImage:
        """The prepared image without its pixels, which the cache remembers longer."""
        key = self.key(url)
        with self._lock:
            described = self._descriptions.get(key)
        return described or replace(self.prepare(url, key), pixels=b"")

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
