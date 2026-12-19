"""Prepare API requests for generation."""

import hashlib
import json
import secrets
import struct
import threading
import weakref
from collections import namedtuple
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from functools import partial
from itertools import count
from pathlib import Path

from jinja2 import TemplateError

from . import images as image_input
from . import protocol as wire
from . import request_fields
from .backend import Job, ReasoningRequest
from .chat_format import REASONING_EFFORTS, named_effort
from .chat_messages import image_urls, normalize_messages, template_messages
from .chat_templates import (
    LATER_SYSTEM_UNSUPPORTED,
    NO_REASONING,
    RESERVED_TEMPLATE_KWARGS,
    render_chat_template,
    template_options,
)
from .diagnostics import print_status
from .documents import render_files
from .errors import (
    APIError,
    ContextLengthError,
    ImageCountError,
    RequestValidationError,
    field_error,
    remaining_request_time,
)
from .latency import LatencyMetrics
from .metrics import is_finite_number
from .output import MAX_STOP_CHARACTERS, KeywordCounts, RejectedCalls
from .serve_options import STRICT_THINKING_MODES
from .tokenization import PromptTokenizer, tokenizable, unquoted
from .tool_schema import (
    ToolPolicy,
    json_grammar,
    normalize_response_format,
    normalize_tools,
    offers_calls,
    tool_grammar,
)

PREPARATION_WAIT_SECONDS = 30.0

# A nonzero temperature below this samples at it.
MIN_SAMPLING_TEMPERATURE = 0.01

# Text completions' output budget when max_tokens is omitted: OpenAI's
# default for the endpoint.
COMPLETION_DEFAULT_MAX_TOKENS = 16


# A video's placeholder, where the template writes one, until its tubelets'
# labeled image placeholders take its place (_expand_videos): no request
# holds its 128 random bits.
VIDEO_RENDER_MARKER = f"__splash_video_{secrets.token_hex(16)}__"
# The most time one video's decoding may take.
VIDEO_SECONDS = 120.0


def _generation_prompt(probed, rendered, tokens, chat_format):
    """Whether the generation prompt opens the chat format's reasoning, and
    how many of the prompt's last tokens it is (zero where they differ from
    its tokens). `probed` is its text and tokens, as the startup probe found
    them for the request's template options, and the rendered prompt must end
    with that text, which is empty only where the model opens its own message
    (chat_format.opens_own_message)."""
    text, ids = probed
    if not (text or chat_format.opens_own_message) or not rendered.endswith(text):
        raise APIError(
            400, "chat template must end with an assistant generation prefix"
        )
    count = len(ids)
    return (
        text.rfind(chat_format.think_open) > text.rfind(chat_format.think_close),
        count if count < len(tokens) and tuple(tokens[-count:]) == ids else 0,
    )


@dataclass
class Prompt:
    messages: list
    # Every tool the request offers: the top-level ones, which those of the
    # leading system messages join, then those each later system message
    # declares, which its declaration holds (_declarations).
    tools: list | None
    tool_policy: ToolPolicy | None
    # How many of them are declared at the top level.
    head_tool_count: int
    reasoning_effort: str | None
    response_schema: dict | bool | None = None
    response_validator: object = None
    preserve_thinking: bool | None = None
    # The request's own chat_template_kwargs enable_thinking, which outranks
    # its reasoning effort (template_options); None where it sets none.
    enable_thinking: bool | None = None
    # Its other template variables, which outrank Splash's own.
    template_kwargs: dict = field(default_factory=dict)
    # The reasoning effort the request sent; None where it sent none.
    sent_effort: str | None = None
    # The reasoning effort its chat_template_kwargs set, which the template
    # renders over the others; None where they set none Splash names, or the
    # template reads none (ChatTemplate.reads_effort).
    template_effort: str | None = None


def _declarations(messages):
    """Normalized messages without the declarations among their leading
    system messages, the tools the system messages declare, and the later
    declarations. A leading system message's tools are declared with the
    top-level tools, as its text leads as one system message: the top-level
    tools come first (normalize_tools), then those, then each later
    declaration's in order. A later declaration keeps its place among the
    messages (_render_prompt)."""
    start = next(
        index for index, message in enumerate(messages) if message["role"] != "system"
    )
    leading = [
        tool for message in messages[:start] for tool in message.get("tools", ())
    ]
    later = [message for message in messages[start:] if "tools" in message]
    messages = [
        message
        for index, message in enumerate(messages)
        if index >= start or "tools" not in message
    ]
    return messages, [*leading, *(t for m in later for t in m["tools"])], later


def _head_tokens(messages, tools, tokens, openings):
    """Where the prompt's head ends: its system message and the tools the
    template renders before any other message, which other conversations of
    the same agent or app share, end where the first other message opens
    (ChatFormat.turn_openings, as `openings`' tokens). The engine keeps a
    state there on first use, so the next conversation resumes past the
    head rather than prefill it again. Zero without a system message first
    or tools, and where no turn opens the format's way, as a custom template
    (--chat-template-file) may write them. A head holds no image: system
    content is text, and images come in user and tool turns."""
    system = bool(messages) and messages[0].get("role") == "system"
    if not (system or tools):
        return 0
    end = len(tokens)
    for ids in openings:
        index = -1
        # Its first token found by list.index, the rest checked there: on an
        # M5 Max a 15,000-token head takes 0.09 ms, where comparing at every
        # token took 3.1 ms.
        while True:
            try:
                index = tokens.index(ids[0], index + 1, end)
            except ValueError:
                break
            if tuple(tokens[index : index + len(ids)]) == ids:
                end = index
                break
    return 0 if end >= len(tokens) else end


# What gives a span's pixels (Frontend._image_pixels) beside an image's data
# URL: a video's tubelet by its URL and its video's cache key (ImageCache.
# video_key), which the URL decodes again only once neither the request nor
# the image cache holds the video, and a pruned video's tubelets with its
# cuts, joined only as the engine asks for them.
_Tubelet = namedtuple("_Tubelet", "url index key")
_PrunedVideo = namedtuple("_PrunedVideo", "tubelets cuts")


def _video_urls(sources):
    """The distinct video URLs a request's pixel sources hold."""
    tubelets = (
        tubelet
        for source in sources
        for tubelet in (source.tubelets if isinstance(source, _PrunedVideo) else (source,))
    )
    return {tubelet.url for tubelet in tubelets if isinstance(tubelet, _Tubelet)}


class _PreparedImages(list):
    """Prepared images in template render order, each video's tubelets in its
    place: `videos` holds each video's tubelet labels, in order,
    `video_ranges` each video's first tubelet and tubelet count, and
    `sources` what gives each one's pixels (Frontend._image_pixels), an
    image's data URL or a video's _Tubelet."""

    def __init__(self):
        super().__init__()
        self.videos = []
        self.video_ranges = []
        self.sources = []


@dataclass
class RenderedPrompt:
    text: str
    tokens: list[int]
    # Described without their pixels (Frontend._prepare_images), and their
    # data URLs.
    images: list
    image_urls: list[str]
    image_positions: list[int]
    thinking: bool
    # Images precede the generation prompt; expanding them keeps this count.
    generation_prompt_tokens: int
    # Where the head ends (_head_tokens); zero without one.
    head_tokens: int = 0


@dataclass(frozen=True)
class GenerationOptions:
    """Sampling, stop and scheduling options, validated alike by every
    generation API."""

    sampling: wire.SamplingParameters
    stop_sequences: tuple[str, ...]
    ignore_eos: bool
    seed: int
    priority: wire.RequestPriority
    cache_salt: int
    # The thinking tokens of a request that thinks, after which its thinking
    # closes; None for no cap.
    thinking_token_budget: int | None
    # Whether its rows take the engine's --control-vector.
    control_vector: bool = False


class Frontend:
    def __init__(
        self,
        tokenizer,
        backend,
        model,
        request_timeout,
        *,
        constraint_factory,
        chat_templates,
        chat_format,
        thinking_codec,
        response_store,
        max_image_pixels=image_input.MAX_PIXELS,
        video_decoder=None,
        video_fps=image_input.VIDEO_FPS,
        video_max_frames=image_input.VIDEO_MAX_FRAMES,
        video_pruning=image_input.VIDEO_PRUNING,
        image_format=image_input.QWEN_IMAGES,
        served_model_names=(),
        announce_served_name=False,
        reasoning_effort=None,
        default_reasoning_effort=None,
        default_thinking_token_budget=None,
        sampling_defaults=None,
        control_vector_key=None,
        strict_thinking="off",
    ):
        # What the engine serves, from its Ready (backend.runtime.capabilities):
        # the context follows the latest engine (max_context); its lanes are
        # the ones the start runs (--max-concurrent-requests) and its vision
        # the model's. Without vision, message normalization
        # rejects image and PDF input before any decoding.
        served = backend.runtime.capabilities
        preparation_capacity = served.max_concurrent_requests
        self.vision = served.vision
        self.latencies = LatencyMetrics()
        self.tokenizer = tokenizer
        # Probed at startup; requests choose among these, never the
        # tokenizer's own.
        self.chat_templates = chat_templates
        # The served family's: how its output reasons and calls tools.
        self.chat_format = chat_format
        # Sized by the first engine's context, which every relaunch asks for.
        self.prompt_tokenizer = PromptTokenizer(
            tokenizer, chat_format.message_boundary, served.max_context_tokens
        )
        # The tokens of each of its turn openings, where a prompt's head ends.
        self.turn_openings = tuple(
            tuple(tokenizer(text, add_special_tokens=False)["input_ids"])
            for text in chat_format.turn_openings
        )
        self.backend = backend
        # The model id the engine loaded. /status reports it, so an alias
        # can never hide what served a request.
        self.model = model
        names = tuple(served_model_names)
        if announce_served_name and not names:
            raise ValueError("announce_served_name needs a served model name")
        # The name generation and scoring responses report.
        self.response_model = names[0] if announce_served_name else model
        # /v1/models order: the name responses report first, so a client
        # configured from data[0] (splash <client>) requests the name it gets
        # back. Every name stays accepted.
        self.model_names = tuple(dict.fromkeys((self.response_model, model, *names)))
        # The effort the server gives every chat request in place of whatever
        # the request says of reasoning (--reasoning-effort); None where each
        # request's own, or the default below, decides.
        self.reasoning_effort = reasoning_effort
        if (
            default_reasoning_effort is not None
            and default_reasoning_effort not in REASONING_EFFORTS
        ):
            raise ValueError("invalid default_reasoning_effort")
        self.default_reasoning_effort = default_reasoning_effort
        if default_thinking_token_budget is not None and (
            not isinstance(default_thinking_token_budget, int)
            or isinstance(default_thinking_token_budget, bool)
            or default_thinking_token_budget < 0
        ):
            raise ValueError("invalid default_thinking_token_budget")
        self.default_thinking_token_budget = default_thinking_token_budget
        # The engine's --control-vector as control_vector_key gives it; None
        # without one.
        self.control_vector_key = control_vector_key
        # Which thinking requests end their thinking only at its close, never
        # at a stop token (--strict-thinking): auto, those that may call a
        # tool; on, every one; off, none.
        if strict_thinking not in STRICT_THINKING_MODES:
            raise ValueError("invalid strict_thinking")
        self.strict_thinking = strict_thinking
        # The served family's published sampling, by field: what a request
        # gets for each of these it leaves out. Each is a value a request may
        # send, so a request that leaves it out is never refused for it.
        self.sampling_defaults = dict(sampling_defaults or {})
        for name, value in self.sampling_defaults.items():
            if request_fields.sampling_refusal(name, value) is not None:
                raise ValueError(f"invalid sampling default {name}={value!r}")
        self.request_timeout = request_timeout
        self.constraint_factory = constraint_factory
        self.max_image_pixels = max_image_pixels
        # The splash binary that decodes video (video-frames), where the
        # family takes video; None rejects it.
        self.video_decoder = video_decoder if chat_format.video_pad else None
        self.video_fps = video_fps
        self.video_max_frames = video_max_frames
        self.video_pruning = video_pruning
        # The served family's: how its tower takes an image.
        self.images = image_input.ImageCache(image_format.prepare)
        self.ids = count(1)
        self.preparation_capacity = preparation_capacity
        self.preparation_slots = threading.BoundedSemaphore(preparation_capacity)
        self.preparation_lock = threading.Lock()
        self.preparation_active = 0
        self.preparation_waiting = 0
        # Each reasoning effort the chat template rejected for a request, its
        # own or the server's, with the alias it rendered instead
        # (render_chat_template): the log says each once, and /status reports
        # them. Under preparation_lock.
        self.effort_aliases = {}
        # The Responses API's stored responses, which /status reports.
        self.response_store = response_store
        self.thinking_codec = thinking_codec
        # The calls the model wrote that the server did not return as calls.
        self.rejected_calls = RejectedCalls()
        # The schema keywords best-effort answers were generated without.
        self.unenforced_keywords = KeywordCounts()

    def accepts_model(self, model):
        """Whether a request may name `model`: a name the server answers to,
        or none, absent or empty, which means the served model."""
        return model in (None, "") or (
            isinstance(model, str) and model in self.model_names
        )

    def check_model(self, body):
        """Refuse a request whose model is one the server does not answer to
        (accepts_model)."""
        if not self.accepts_model(body.get("model")):
            raise APIError(404, f"model {body['model']} not found", "model_not_found")

    @property
    def max_context(self):
        """The context the latest engine serves: a relaunch whose plan holds
        less serves that, until a later one regains the first's."""
        return self.backend.runtime.capabilities.max_context_tokens

    @property
    def input_modalities(self):
        """The one list /status, /v1/models and client setup report."""
        return ["text", "image", "pdf"] if self.vision else ["text"]

    @property
    def reasoning_switch(self):
        """Whether a request's reasoning effort or enable_thinking turns the
        model's reasoning on and off, as /status reports: where the family's
        prompt switches it (ChatFormat.prompt_switches_reasoning) and the
        server has not set every request's effort itself."""
        return (
            self.chat_format.prompt_switches_reasoning and self.reasoning_effort is None
        )

    @property
    def reasoning(self):
        """What /v1/models reports of reasoning: the default template's
        (ChatTemplate.reasoning), with the server's default effort in place of
        the template's own, named by the listed effort it renders like; no
        efforts where a request's effort decides nothing, reaching no model
        (ChatFormat.reasoning_switch) or replaced by the server's, so that a
        client offers none."""
        if not self.chat_format.reasoning_switch or self.reasoning_effort is not None:
            return dict(NO_REASONING)
        template = self.chat_templates.select(None)
        reasoning = dict(template.reasoning)
        if (effort := self.default_reasoning_effort) is not None:
            reasoning["thinks"] = effort != "none"
            reasoning["default"] = template.effort_names.get(effort)
        return reasoning

    def status(self):
        status = self.backend.status()
        # The app shows the context the server serves now.
        status["capabilities"] = {"max_context_tokens": self.max_context}
        status["vision"] = self.vision
        status["input_modalities"] = self.input_modalities
        status["reasoning_switch"] = self.reasoning_switch
        status["reasoning_effort"] = self.reasoning_effort
        status["chat_template"] = self.chat_templates.status()
        with self.preparation_lock:
            status["frontend"] = {
                "preparation_capacity": self.preparation_capacity,
                "active": self.preparation_active,
                "waiting": self.preparation_waiting,
            }
            status["reasoning_effort_aliases"] = dict(self.effort_aliases)
        status["grammar_cache"] = self.constraint_factory.stats()
        status["response_store"] = self.response_store.stats()
        status["tool_calls"] = {"rejected": self.rejected_calls.stats()}
        status["structured_output"] = {
            "keywords_not_enforced": self.unenforced_keywords.stats()
        }
        status["strict_thinking"] = {
            "mode": self.strict_thinking,
            **self.backend.strict_thinking_stats(),
        }
        status["image_cache"] = self.images.stats()
        status["tokenizer_cache"] = self.prompt_tokenizer.stats()
        status["latency"] = self.latencies.snapshot()
        return status

    def _prepare_images(self, messages, deadline, *, check_context=True, pins=None):
        """The images in template render order: content parts in message
        order, images in document order, each video's tubelets in its place
        (_PreparedImages). An image or video is described without its
        pixels, which the engine asks for those it encodes (_image_pixels):
        one the image cache remembers is not decoded, and a video it decodes
        a generation request holds (`pins`) until its first token."""
        parts = [
            part
            for message in messages
            if isinstance(message.get("content"), list)
            for part in message["content"]
            if part.get("type") in ("image_url", "video_url")
        ]
        limit = wire.MAX_IMAGE_SPANS
        if len(parts) > limit:
            raise ImageCountError()
        prepared = _PreparedImages()
        tokens = 0
        for part in parts:
            # An image can take a few hundred milliseconds to decode; an
            # expired request starts no more of them.
            remaining = remaining_request_time(deadline)
            try:
                if part["type"] == "video_url":
                    if self.video_decoder is None:
                        raise APIError(
                            400, "video input is not supported by this model"
                        )
                    url = part["video_url"]["url"]
                    payload = self._video_payload(url)
                    key = self._video_key(payload)
                    video, pixels = self.images.describe_video(
                        payload,
                        self.video_decoder,
                        self.video_fps,
                        self.video_max_frames,
                        min(VIDEO_SECONDS, remaining),
                        key,
                    )
                    if pixels is not None and pins is not None:
                        pins.add(key, pixels)
                    del payload, pixels
                    items = video.tubelets
                    sources = [_Tubelet(url, i, key) for i in range(len(items))]
                    prepared.videos.append(video.labels)
                    prepared.video_ranges.append((len(prepared), len(items)))
                    # Count the rows EVS keeps, not every tubelet's.
                    tokens -= sum(item.tokens for item in items) - self._kept_rows(
                        items, 0, len(items)
                    )
                else:
                    url = part["image_url"]["url"]
                    items = (
                        self.images.describe(
                            image_input.decode_data_url(url), self.max_image_pixels
                        ),
                    )
                    sources = [url]
                for image, source in zip(items, sources):
                    tokens += image.tokens
                    # A video's tubelets (frame pairs) count as images.
                    if len(prepared) >= limit:
                        raise ImageCountError()
                    if check_context and tokens >= self.max_context:
                        raise ContextLengthError(
                            tokens, self.max_context - 1, image_tokens_only=True
                        )
                    prepared.append(image)
                    prepared.sources.append(source)
            except image_input.ImageError as error:
                raise APIError(400, str(error)) from error
        return prepared

    @staticmethod
    def _video_payload(url):
        return image_input.decode_data_url(url, "video", image_input.MAX_VIDEO_BYTES)

    def _video_key(self, payload):
        return self.images.video_key(payload, self.video_fps, self.video_max_frames)

    def _video(self, tubelet, seconds, pins=None):
        """The video of a `tubelet` with its pixels: the request's own
        (`pins`), else the image cache's, else its URL's decoded again; then
        the request holds it."""
        video = pins.get(tubelet.key) if pins is not None else None
        if video is None:
            video = self.images.cached_video(tubelet.key)
            if video is None:
                video = self.images.prepare_video(
                    self._video_payload(tubelet.url),
                    self.video_decoder,
                    self.video_fps,
                    self.video_max_frames,
                    seconds,
                    tubelet.key,
                )
            if pins is not None:
                pins.add(tubelet.key, video)
        return video

    def _pixel_provider(self, sources, pins):
        """What gives the request's pixels (runtime.PixelProvider); its
        videos' hold ends with it, if not before."""
        provider = partial(self._image_pixels, sources, pins=pins)
        if pins is not None:
            weakref.finalize(provider, pins.release)
        return provider

    def _image_pixels(self, sources, index, pins=None):
        """The pixels of a request's span `index`, which the engine asked for
        (runtime.PixelProvider): an image's from its data URL, a video
        tubelet's (_Tubelet), or a pruned video's tubelets' and cuts
        (_PrunedVideo), each video taken once (_video)."""
        source = sources[index]
        if isinstance(source, bytes):
            return source
        try:
            if isinstance(source, (_PrunedVideo, _Tubelet)):
                tubelets = source.tubelets if isinstance(source, _PrunedVideo) else (source,)
                videos = {}
                parts = []
                for tubelet in tubelets:
                    if not isinstance(tubelet, _Tubelet):
                        parts.append(tubelet)
                        continue
                    if tubelet.key not in videos:
                        videos[tubelet.key] = self._video(tubelet, VIDEO_SECONDS, pins)
                    parts.append(videos[tubelet.key].tubelets[tubelet.index].pixels)
                if isinstance(source, _PrunedVideo):
                    parts.append(source.cuts)
                return b"".join(parts)
            payload = image_input.decode_data_url(source)
            return self.images.prepare(payload, self.max_image_pixels).pixels
        except image_input.ImageError as error:
            raise APIError(400, str(error)) from error

    def _video_source(self, source):
        """The template `source` with each video placeholder it writes as
        VIDEO_RENDER_MARKER."""
        video_pad = self.chat_format.video_pad
        for site in self.chat_format.video_sites:
            source = source.replace(site, site.replace(video_pad, VIDEO_RENDER_MARKER))
        return source

    def _expand_videos(self, rendered, videos):
        """The rendered prompt with each video's marker as its tubelets, one
        labeled image placeholder each, as the processor widens the
        template's <video>: text the template writes, which encodes as its
        tokens."""
        pieces = rendered.split(VIDEO_RENDER_MARKER)
        if len(pieces) != len(videos) + 1:
            raise APIError(400, "video count does not match the rendered template")
        pad = self.chat_format.image_pad
        return pieces[0] + "".join(
            "\n".join(label + pad for label in labels) + piece
            for labels, piece in zip(videos, pieces[1:])
        )

    def _image_positions(self, tokens, count):
        """Where each of the `count` images' pads is among the prompt's
        tokens. Text a client sent encodes as no added token, so each pad is
        one the template (or _expand_videos) wrote."""
        pad_id = self.tokenizer.convert_tokens_to_ids(self.chat_format.image_pad)
        positions = [index for index, token in enumerate(tokens) if token == pad_id]
        if len(positions) != count:
            raise APIError(400, "image count does not match the rendered template")
        return positions

    def _image_wrap(self):
        """The tokens before and after each image's pads: its family's open
        and close, if any."""
        return [
            [self.tokenizer.convert_tokens_to_ids(tag)] if tag else []
            for tag in (self.chat_format.image_open, self.chat_format.image_close)
        ]

    def _image_token_count(self, prompt_tokens, prepared):
        """The prompt's length once each image's placeholder is widened,
        within its family's open and close, less the rows EVS prunes."""
        wrap = sum(map(len, self._image_wrap()))
        pruned = sum(
            count * prepared[start].tokens - self._kept_rows(prepared, start, count)
            for start, count in getattr(prepared, "video_ranges", ())
        )
        return (
            len(prompt_tokens)
            + sum(image.tokens - 1 + wrap for image in prepared)
            - pruned
        )

    def _kept_rows(self, prepared, start, count):
        """The tubelet rows EVS keeps of a video, as compute_retained_tokens_count
        counts them; all of them for a single tubelet or no pruning."""
        rows = prepared[start].tokens
        if not self.video_pruning or count < 2:
            return count * rows
        return max(rows, int(count * rows * (1 - self.video_pruning)))

    def _expand_image_pads(self, prompt_tokens, prepared, positions):
        """Widens the template's single placeholder per image to the image's
        merged token count and returns the spans the engine injects into."""
        token_count = self._image_token_count(prompt_tokens, prepared)
        if token_count >= self.max_context:
            raise ContextLengthError(token_count, self.max_context - 1)
        expanded, spans, cursor = [], [], 0
        pad_id = self.tokenizer.convert_tokens_to_ids(self.chat_format.image_pad)
        image_open, image_close = self._image_wrap()
        for position, image in zip(positions, prepared):
            expanded.extend(prompt_tokens[cursor:position])
            expanded.extend(image_open)
            spans.append(
                wire.ImageSpan(
                    len(expanded),
                    image.tokens,
                    image.grid_height,
                    image.grid_width,
                    image.digest_lo,
                    image.digest_hi,
                    image.frames,
                    content_height=image.content_height,
                    content_width=image.content_width,
                    patch=image.patch,
                )
            )
            expanded.extend([pad_id] * image.tokens)
            expanded.extend(image_close)
            cursor = position + 1
        expanded.extend(prompt_tokens[cursor:])
        sources = list(prepared.sources)
        ranges = prepared.video_ranges
        if ranges and self.video_pruning:
            expanded, spans, sources = self._prune_videos(
                expanded, spans, sources, prepared, ranges, pad_id
            )
            # A pruned video's pixels, all its tubelets', come in one frame.
            if any(span.pixel_bytes > wire.MAX_SPAN_PIXEL_BYTES for span in spans):
                raise APIError(400, "a video's frames exceed what one request can carry")
        return expanded, tuple(spans), sources

    def _prune_videos(self, expanded, spans, pixels, prepared, ranges, pad_id):
        """Folds each video's tubelet spans into one pruned span
        (wire.ImageSpan.text_tokens): the text between its tubelets, then a
        placeholder per row EVS keeps. The engine lays them out as the
        processor would once it has chosen the rows."""
        starts = dict(ranges)
        tokens, folded, staged = [], [], []
        cursor = index = 0
        while index < len(spans):
            count = starts.get(index, 1)
            group = spans[index : index + count]
            first, last = group[0], group[-1]
            kept = self._kept_rows(prepared, index, count)
            if kept == count * first.tokens:
                for span, image_pixels in zip(group, pixels[index : index + count]):
                    tokens.extend(expanded[cursor : span.offset])
                    folded.append(replace(span, offset=len(tokens)))
                    tokens.extend(expanded[span.offset : span.offset + span.tokens])
                    cursor = span.offset + span.tokens
                    staged.append(image_pixels)
                index += count
                continue
            tokens.extend(expanded[cursor : first.offset])
            text, cuts = [], []
            for previous, span in zip((None, *group), group):
                if previous is not None:
                    text.extend(
                        expanded[previous.offset + previous.tokens : span.offset]
                    )
                cuts.append(len(text))
            # The rows hold the text's embeddings in the cuts' places too.
            digest = hashlib.sha256(
                b"".join(struct.pack("<QQ", s.digest_lo, s.digest_hi) for s in group)
                + struct.pack(f"<II{len(text)}I{count}I", kept, len(text), *text, *cuts)
            ).digest()
            lo, hi = struct.unpack("<QQ", digest[:16])
            folded.append(
                wire.ImageSpan(
                    len(tokens),
                    len(text) + kept,
                    first.grid_height,
                    first.grid_width,
                    lo,
                    hi,
                    first.frames,
                    count,
                    len(text),
                    patch=first.patch,
                    cuts=tuple(cuts),
                )
            )
            tokens.extend(text)
            tokens.extend([pad_id] * kept)
            staged.append(
                _PrunedVideo(
                    tuple(pixels[index : index + count]),
                    struct.pack(f"<{count}I", *cuts),
                )
            )
            cursor = last.offset + last.tokens
            index += count
        tokens.extend(expanded[cursor:])
        return tokens, folded, staged

    def request_deadline(self, body, started_at):
        timeout = body.get("timeout")
        if timeout is None:
            timeout = self.request_timeout
        elif not is_finite_number(timeout) or timeout <= 0:
            raise RequestValidationError(
                [field_error(["timeout"], "timeout must be positive")]
            )
        return started_at + min(timeout, self.request_timeout)

    def prepare(
        self,
        body,
        *,
        deadline,
        flags=wire.RequestFlag(0),
        output_field=None,
        stop_field="stop",
    ):
        """A Chat request, or a Messages request converted to Chat, with the
        request's own flags (request_fields.generation). Errors on the output
        limit name output_field, and errors on the stops' limits stop_field,
        that API's own fields."""
        with self.preparation(deadline) as without_slot:
            return self.chat_job(
                body,
                deadline=deadline,
                without_slot=without_slot,
                flags=flags,
                output_field=output_field,
                stop_field=stop_field,
            )

    def prepare_completion(self, body, *, deadline, flags=wire.RequestFlag(0)):
        """A text completion, with the request's own flags
        (request_fields.generation): the prompt generates as given, with no
        chat template, reasoning split, tools or images."""
        with self.preparation(deadline):
            self.check_model(body)
            # A request generates one text and returns only that text.
            for field in ("suffix", "logprobs"):
                if field in body:
                    raise APIError(400, f"{field} is not supported")
            if body.get("echo", False) is not False:
                raise APIError(400, "echo is not supported")
            for field in ("best_of", "n"):
                value = body.get(field, 1)
                if not isinstance(value, int) or isinstance(value, bool) or value != 1:
                    raise APIError(400, f"{field} must be 1")
            options = self._generation_options(body)
            # A text completion has no reasoning split, so no thinking is
            # tracked to close.
            if body.get("thinking_token_budget") not in (None, -1):
                raise APIError(
                    400, "thinking_token_budget is not supported for text completions"
                )
            prompt_tokens = self._completion_prompt(body.get("prompt"))
            remaining_request_time(deadline)
            requested = body.get("max_tokens")
            max_new = self._output_budget(
                COMPLETION_DEFAULT_MAX_TOKENS if requested is None else requested,
                prompt_tokens,
                "max_tokens",
            )
            return self._generation_job(
                options, prompt_tokens, max_new, deadline, flags
            )

    def _completion_prompt(self, prompt):
        """A string encodes as a raw prompt, with the tokenizer's own special
        tokens such as a BOS; token ids must be in its vocabulary."""
        if isinstance(prompt, str):
            try:
                tokens = self._tokenize(prompt, add_special_tokens=True)["input_ids"]
            except Exception as error:
                raise APIError(400, "prompt could not be tokenized") from error
        elif isinstance(prompt, list) and all(type(token) is int for token in prompt):
            vocabulary = len(self.tokenizer)
            if any(not 0 <= token < vocabulary for token in prompt):
                raise APIError(400, "prompt token ids must be in the vocabulary")
            tokens = prompt
        else:
            raise APIError(400, "prompt must be one string or one array of token ids")
        if not tokens:
            raise APIError(400, "prompt must not be empty")
        return list(tokens)

    def count_tokens(self, body, *, deadline):
        with self.preparation(deadline) as without_slot:
            cache_salt = request_fields.cache_salt(body)
            prompt = self._prepare_prompt(
                body, None, deadline=deadline, without_slot=without_slot
            )
            rendered = self._render_prompt(
                prompt, deadline, cache_salt, check_context=False
            )
            return self._image_token_count(rendered.tokens, rendered.images)

    def tokenize(self, body, *, deadline):
        content = body.get("content")
        if not isinstance(content, str):
            raise APIError(400, "content must be a string")
        add_special = body.get("add_special", False)
        if not isinstance(add_special, bool):
            raise APIError(400, "add_special must be a boolean")
        for option, supported in (("parse_special", True), ("with_pieces", False)):
            if body.get(option, supported) is not supported:
                raise APIError(
                    400, f"only {option}={str(supported).lower()} is supported"
                )
        with self.preparation(deadline):
            try:
                tokens = self._tokenize(content, add_special_tokens=add_special)[
                    "input_ids"
                ]
            except Exception as error:
                raise APIError(400, "content could not be tokenized") from error
            remaining_request_time(deadline)
            return tokens

    def score_job(self, prompt_tokens, slot_ids, deadline, priority, cache_salt):
        """A job that reads the logits of `slot_ids` where the prompt ends and
        generates nothing: what a scoring API submits."""
        return Job(
            request_id=next(self.ids),
            prompt_tokens=prompt_tokens,
            max_new_tokens=0,
            seed=0,
            sampling=wire.SamplingParameters(),
            deadline=deadline,
            priority=priority,
            score_tokens=tuple(slot_ids),
            public_id=secrets.token_hex(16),
            cache_salt=self._projected_salt(cache_salt),
        )

    def _projected_salt(self, salt):
        """The cache salt of a request whose rows take the engine's control
        vector: its own, keyed by the vector, so that its prompts share cache
        only with requests that project the same directions; a request
        without it keeps its own, whose cache is a stock engine's."""
        if self.control_vector_key is None:
            return salt
        digest = hashlib.blake2b(
            salt.to_bytes(16, "little"),
            digest_size=16,
            key=self.control_vector_key,
            person=b"splash-cvec",
        ).digest()
        return int.from_bytes(digest, "little")

    def apply_template(self, body, *, deadline):
        add_generation_prompt = body.get("add_generation_prompt", True)
        if not isinstance(add_generation_prompt, bool):
            raise APIError(400, "add_generation_prompt must be a boolean")
        with self.preparation(deadline) as without_slot:
            cache_salt = request_fields.cache_salt(body)
            prompt = self._prepare_prompt(
                body, None, deadline=deadline, without_slot=without_slot
            )
            return self._render_prompt(
                prompt,
                deadline,
                cache_salt,
                check_context=False,
                add_generation_prompt=add_generation_prompt,
            ).text

    @contextmanager
    def preparation(self, deadline):
        """Hold a preparation slot while the request prepares. Yields a
        context manager under which the request holds none: it gives its
        slot back to wait for and use the PDF worker, which slots do not
        bound, and takes one again after, unless it failed meanwhile."""
        self._take_preparation_slot(deadline)
        held = True

        @contextmanager
        def without_slot():
            nonlocal held
            self._give_preparation_slot()
            held = False
            yield
            self._take_preparation_slot(deadline)
            held = True

        try:
            remaining_request_time(deadline)
            with self.latencies.measure("preparation"):
                yield without_slot
        finally:
            if held:
                self._give_preparation_slot()

    def _take_preparation_slot(self, deadline):
        remaining = remaining_request_time(deadline)
        with self.preparation_lock:
            self.preparation_waiting += 1
        with self.latencies.measure("preparation_queue"):
            acquired = self.preparation_slots.acquire(
                timeout=min(remaining, PREPARATION_WAIT_SECONDS)
            )
        with self.preparation_lock:
            self.preparation_waiting -= 1
            if acquired:
                self.preparation_active += 1
        if not acquired:
            remaining_request_time(deadline)
            raise APIError(
                503,
                "frontend preparation capacity is exhausted",
                "frontend_overloaded",
            )

    def _give_preparation_slot(self):
        with self.preparation_lock:
            self.preparation_active -= 1
        self.preparation_slots.release()

    def _prepare_prompt(self, body, tool_namespaces, *, deadline, without_slot):
        self.check_model(body)
        # Every API's effort enters here; everything after reads it as the
        # effort it names (named_effort), as the default and the server's
        # effort already are.
        sent_effort = body.get("reasoning_effort")
        if sent_effort is not None:
            sent_effort = named_effort(sent_effort)
            if sent_effort is None:
                raise APIError(400, "invalid reasoning_effort")
        reasoning_effort = sent_effort
        if reasoning_effort is None:
            reasoning_effort = self.default_reasoning_effort
        preserve_thinking = body.get("preserve_thinking")
        if preserve_thinking is not None and not isinstance(preserve_thinking, bool):
            raise APIError(400, "preserve_thinking must be a boolean")
        template_kwargs = body.get("chat_template_kwargs")
        if template_kwargs is None:
            template_kwargs = {}
        elif not isinstance(template_kwargs, dict):
            raise APIError(400, "chat_template_kwargs must be an object")
        elif reserved := sorted(RESERVED_TEMPLATE_KWARGS & template_kwargs.keys()):
            raise APIError(400, f"chat_template_kwargs cannot set {reserved[0]}")
        template_kwargs = dict(template_kwargs)
        enable_thinking = template_kwargs.pop("enable_thinking", None)
        if enable_thinking is not None and not isinstance(enable_thinking, bool):
            raise APIError(
                400, "chat_template_kwargs enable_thinking must be a boolean"
            )
        # A top-level enable_thinking is the template variable's switch sent
        # outside it: one value, sent either way.
        top_level = body.get("enable_thinking")
        if top_level is not None:
            if not isinstance(top_level, bool):
                raise APIError(400, "enable_thinking must be a boolean")
            if enable_thinking not in (None, top_level):
                raise APIError(
                    400,
                    "enable_thinking and chat_template_kwargs enable_thinking differ",
                )
            enable_thinking = top_level
        if self.reasoning_effort is not None:
            # The server's effort is every request's, as though each had sent
            # it and nothing else of reasoning: it replaces the request's
            # effort, its enable_thinking, which would outrank an effort, and
            # a reasoning_effort among its template variables, which would
            # outrank Splash's own. It follows the request's own checks, so a
            # malformed field is refused as without it.
            reasoning_effort, enable_thinking = self.reasoning_effort, None
            template_kwargs.pop("reasoning_effort", None)
        template_effort = template_kwargs.get("reasoning_effort")
        messages, system_tools, later = _declarations(
            normalize_messages(
                body.get("messages"),
                vision=self.vision,
                frames_text_parts=self.chat_templates.frames_text_parts,
            )
        )
        # Every declaration's tools share one name space, tool_choice and
        # grammar with the top-level ones.
        tools, tool_policy = normalize_tools(
            body.get("tools"),
            body.get("tool_choice"),
            body.get("parallel_tool_calls", True),
            tool_namespaces,
            system_tools=system_tools,
            syntax=self.chat_format.call_syntax,
        )
        head_count = len(tools or ()) - sum(len(message["tools"]) for message in later)
        offset = head_count
        for message in later:
            end = offset + len(message["tools"])
            message["tools"] = tools[offset:end]
            offset = end
        response_schema, response_validator = normalize_response_format(
            body.get("response_format")
        )
        # PDFs render only once the whole request is checked: a render holds
        # the one PDF worker for up to 30 s.
        messages = template_messages(
            render_files(messages, deadline=deadline, without_slot=without_slot),
            syntax=self.chat_format.call_syntax,
        )
        return Prompt(
            messages,
            tools,
            tool_policy,
            head_count,
            reasoning_effort,
            response_schema,
            response_validator,
            preserve_thinking,
            enable_thinking,
            template_kwargs,
            sent_effort,
            template_effort
            if template_effort in REASONING_EFFORTS
            and self.chat_templates.select(tools).reads_effort
            else None,
        )

    def _tokenize(self, text, **options):
        with self.latencies.measure("tokenization"):
            return self.tokenizer(tokenizable(text), **options)

    def _apply_chat_template(self, messages, source, options):
        """The prompt the template `source` renders from the request's
        messages and template variables, each quoted (PromptTokenizer.quote)
        as text a client sent: what a message, a tool definition or a
        variable spells is never the template's own tag; and the alias it
        rendered in place of the reasoning effort (render_chat_template)."""
        with self.latencies.measure("template"):
            quote = self.prompt_tokenizer.quote
            return render_chat_template(
                self.tokenizer,
                quote(messages),
                {
                    "tokenize": False,
                    "return_dict": False,
                    "chat_template": source,
                    **{name: quote(value) for name, value in options.items()},
                },
            )

    def _report_effort_alias(self, effort, alias):
        """Log once that the chat template rejects the reasoning effort
        `effort` and requests with it are served as `alias`: every such
        request renders the same way, and a line for each would only repeat
        it."""
        with self.preparation_lock:
            if effort in self.effort_aliases:
                return
            self.effort_aliases[effort] = alias
        print_status(
            f"Reasoning effort · {effort} is served as {alias}: "
            f"the chat template of {self.model} rejects {effort}"
        )

    def _render_prompt(
        self,
        prompt,
        deadline,
        cache_salt,
        *,
        check_context=True,
        add_generation_prompt=True,
        pins=None,
    ):
        """The prompt rendered and tokenized, with its images described
        (_prepare_images)."""
        chat_template = self.chat_templates.select(prompt.tools)
        messages, tools, source = prompt.messages, prompt.tools, chat_template.source
        # A later declaration is no system message the template must accept.
        without_declarations = [
            message for message in messages if "tools" not in message
        ]
        if not chat_template.accepts(without_declarations):
            raise APIError(400, LATER_SYSTEM_UNSUPPORTED)
        if len(without_declarations) < len(messages):
            # Its tools render where it occurs where the template can declare
            # them there, which keeps the earlier turns' tokens; else with the
            # top-level tools, which changes the prompt from those on.
            if chat_template.declaring_source is None:
                messages = without_declarations
            else:
                tools = tools[: prompt.head_tool_count]
                source = chat_template.declaring_source
        options = {
            **template_options(
                reasoning_effort=prompt.reasoning_effort,
                preserve_thinking=prompt.preserve_thinking,
                tools=tools,
                add_generation_prompt=add_generation_prompt,
                enable_thinking=prompt.enable_thinking,
            ),
            **prompt.template_kwargs,
        }
        with self.latencies.measure("images"):
            images = self._prepare_images(
                messages, deadline, check_context=check_context, pins=pins
            )
        remaining_request_time(deadline)
        try:
            videos = images.videos if images else ()
            if videos:
                source = self._video_source(source)
            try:
                rendered, alias = self._apply_chat_template(messages, source, options)
            except TemplateError:
                # The server's default effort reaches the template as its
                # enable_thinking too, which a template may refuse beside the
                # effort the request's chat_template_kwargs set, as Qwen4's
                # refuses enable_thinking=true with reasoning_effort=off: such
                # a request renders as it would without the default.
                if (
                    prompt.sent_effort is not None
                    or prompt.enable_thinking is not None
                    or prompt.template_kwargs.get("reasoning_effort") is None
                    or not chat_template.reads_effort
                    or "enable_thinking" not in options
                ):
                    raise
                del options["enable_thinking"]
                rendered, alias = self._apply_chat_template(messages, source, options)
            if videos:
                rendered = self._expand_videos(rendered, videos)
            with self.latencies.measure("tokenization"):
                tokens = self.prompt_tokenizer.encode(rendered, cache_salt)
        except APIError:
            raise
        except Exception as error:
            frame = error.__traceback__
            template_frame = None
            while True:
                if frame.tb_frame.f_code.co_filename == "<template>":
                    template_frame = frame
                if frame.tb_next is None:
                    break
                frame = frame.tb_next
            frame = template_frame or frame
            location = Path(frame.tb_frame.f_code.co_filename).name
            print_status(
                f"Template error · {type(error).__name__} · {location}:{frame.tb_lineno}",
                error=True,
            )
            # The client reads a template's own refusal, such as a system
            # message it does not take, with what it names of the request
            # as the request sent it; other errors may carry internals, and
            # the log keeps no request content.
            reason = (
                f": {unquoted(str(error))}" if isinstance(error, TemplateError) else ""
            )
            raise APIError(400, f"messages could not be rendered{reason}") from error
        if alias is not None:
            self._report_effort_alias(options["reasoning_effort"], alias)
        # The text the model reads; the marks said how it encodes.
        rendered = unquoted(rendered)
        # Text a client sent encodes as no added token, so each pad among the
        # tokens is one the template wrote for an image.
        positions = self._image_positions(tokens, len(images)) if images else []
        remaining_request_time(deadline)
        thinking, generation_prompt_tokens = False, 0
        if add_generation_prompt:
            thinking, generation_prompt_tokens = _generation_prompt(
                chat_template.generation_prompt(options),
                rendered,
                tokens,
                self.chat_format,
            )
        head_tokens = _head_tokens(messages, tools, tokens, self.turn_openings)
        return RenderedPrompt(
            rendered,
            tokens,
            images,
            image_urls(messages),
            positions,
            thinking,
            generation_prompt_tokens,
            head_tokens,
        )

    def chat_job(self, body, **fields):
        """The generation job of a Chat body (_chat_job): the videos its
        preparation decodes it holds until its first token (Job.release_pixels),
        and lets go at once where it fails."""
        pins = image_input.VideoPins(self.images) if self.video_decoder else None
        try:
            return self._chat_job(body, pins=pins, **fields)
        except BaseException:
            if pins is not None:
                pins.release()
            raise

    def _chat_job(
        self,
        body,
        *,
        deadline,
        without_slot,
        pins,
        flags=wire.RequestFlag(0),
        output_field=None,
        stop_field="stop",
        tool_namespaces=None,
    ):
        """The generation job of a Chat body, prepared while the caller holds
        a preparation slot (preparation(), which yields `without_slot`), with
        the request's own flags (request_fields.generation). tool_namespaces
        names each tool the model sees under another name, as the request
        names it."""
        # Fields checked without the prompt fail before it is prepared, which
        # can render documents and build validators.
        options = self._generation_options(body, stop_field)
        n = body.get("n", 1)
        logprobs = body.get("logprobs")
        if (
            not isinstance(n, int)
            or isinstance(n, bool)
            or n != 1
            or (logprobs is not None and (not isinstance(logprobs, bool) or logprobs))
            or body.get("top_logprobs") is not None
        ):
            raise APIError(
                400, "n, logprobs and top_logprobs are not currently supported"
            )
        prompt = self._prepare_prompt(
            body, tool_namespaces, deadline=deadline, without_slot=without_slot
        )
        tools, tool_policy = prompt.tools, prompt.tool_policy
        response_schema, response_validator = (
            prompt.response_schema,
            prompt.response_validator,
        )
        # Constrained tool calls and structured output generate under a
        # grammar, which decides where the output ends; tools beside a
        # response schema share one.
        tool_constrained = tool_policy is not None and (
            tool_policy.constrained or response_schema is not None
        )
        constrained = tool_constrained or response_schema is not None
        if options.ignore_eos and constrained:
            raise APIError(
                400,
                "ignore_eos cannot be combined with constrained tool calls, "
                "tool_choice none or structured output",
            )
        rendered = self._render_prompt(prompt, deadline, options.cache_salt, pins=pins)
        prompt_tokens, prepared_images = rendered.tokens, rendered.images
        image_positions, thinking = rendered.image_positions, rendered.thinking
        constraint = None
        remaining_request_time(deadline)
        if constrained:
            with self.latencies.measure("grammar"):
                if tool_constrained:
                    constraint = self.constraint_factory.create(
                        tool_grammar(
                            tool_policy,
                            thinking,
                            response_schema,
                            chat_format=self.chat_format,
                        ),
                        timeout=remaining_request_time(deadline),
                        prefixes=lambda: self._call_openings(tool_policy, thinking),
                    )
                else:
                    constraint = self.constraint_factory.create(
                        json_grammar(
                            response_schema, thinking, chat_format=self.chat_format
                        ),
                        timeout=remaining_request_time(deadline),
                    )
        remaining_request_time(deadline)
        tools_signature = None
        if tools:
            digest = hashlib.sha1(
                json.dumps(tools, sort_keys=True, separators=(",", ":")).encode()
            ).hexdigest()[:8]
            tools_signature = (len(tools), digest)
        image_spans, pixel_sources = (), ()
        if prepared_images:
            prompt_tokens, image_spans, pixel_sources = self._expand_image_pads(
                prompt_tokens, prepared_images, image_positions
            )
        remaining_request_time(deadline)
        requested = body.get("max_completion_tokens", body.get("max_tokens"))
        if output_field is None:
            # Chat takes either field; errors name the one the client sent.
            output_field = (
                "max_completion_tokens"
                if "max_completion_tokens" in body
                else "max_tokens"
            )
        max_new = self._output_budget(requested, prompt_tokens, output_field)
        # Output a grammar ends, or that ignores its stop tokens, thinks as
        # the model does; auto holds an agent's turns, the output of a
        # request that may call a tool.
        if (
            thinking
            and constraint is None
            and not options.ignore_eos
            and (
                self.strict_thinking == "on"
                or (self.strict_thinking == "auto" and offers_calls(tool_policy))
            )
        ):
            flags |= wire.RequestFlag.STRICT_THINKING
        return self._generation_job(
            options,
            prompt_tokens,
            max_new,
            deadline,
            flags,
            thinking=thinking,
            reasoning=ReasoningRequest(
                prompt.sent_effort,
                prompt.reasoning_effort,
                prompt.enable_thinking,
                prompt.template_effort,
            ),
            chat_format=self.chat_format,
            # A generation prompt that opens the reasoning (thinking) or a
            # model that opens it itself (think_start_ids) is a budget's.
            thinking_token_budget=(
                options.thinking_token_budget
                if thinking or self.chat_format.think_start_ids
                else None
            ),
            tool_policy=tool_policy,
            response_validator=response_validator,
            response_format=body.get("response_format"),
            constraint=constraint,
            image_spans=image_spans,
            # Made here, not held in a local: a template's error keeps this
            # frame in reference cycles until the cycle collector runs, and
            # what gives the pixels holds their charged sources.
            pixel_provider=(
                self._pixel_provider(pixel_sources, pins) if image_spans else None
            ),
            release_pixels=pins.release if pins is not None else None,
            # The provider holds each video's URL beside the images'.
            image_source_bytes=sum(map(len, rendered.image_urls))
            + sum(map(len, _video_urls(pixel_sources))),
            tools_signature=tools_signature,
            generation_prompt_tokens=rendered.generation_prompt_tokens,
            head_tokens=rendered.head_tokens,
            requested_max_new_tokens=requested,
        )

    def _call_openings(self, policy, thinking):
        """The tokens that begin each strict tool's call as a turn's first,
        after the close of the reasoning the generation prompt opened. Its
        parameter names may come next, so a tool with more of them than the
        parser admits fails there."""
        chat_format = self.chat_format
        reasoning = [chat_format.think_end_id] if thinking else []
        return [
            (
                reasoning
                + self._tokenize(
                    chat_format.call_syntax.opening(name), add_special_tokens=False
                )["input_ids"],
                f"tool {name} has too many parameters to constrain",
            )
            for name in policy.schemas
            if name in policy.strict
        ]

    def _generation_options(self, body, stop_field="stop"):
        numbers = {}
        for name, (default, _, _) in request_fields.SAMPLING_NUMBERS.items():
            value = body.get(name, self.sampling_defaults.get(name, default))
            if (refusal := request_fields.sampling_refusal(name, value)) is not None:
                raise APIError(400, refusal)
            numbers[name] = float(value)
        if 0 < numbers["temperature"] < MIN_SAMPLING_TEMPERATURE:
            numbers["temperature"] = MIN_SAMPLING_TEMPERATURE
        # A top_k of 0 or -1 keeps every token, which the frame says with 0. A
        # top_k past the vocabulary keeps every token too, so one past the
        # frame's u32 is sent as its largest value.
        top_k = body.get("top_k", self.sampling_defaults.get("top_k", 0))
        if (refusal := request_fields.sampling_refusal("top_k", top_k)) is not None:
            raise APIError(400, refusal)
        top_k = min(max(top_k, 0), 0xFFFFFFFF)
        # Chat's stop, which another API's dialect converts its own field to.
        stop = body.get("stop")
        if stop is None:
            stop_sequences = ()
        elif isinstance(stop, str) and stop:
            stop_sequences = (stop,)
        elif isinstance(stop, list) and all(
            isinstance(value, str) and value for value in stop
        ):
            stop_sequences = tuple(stop)
        else:
            raise APIError(400, "stop must be a string or up to four strings")
        # Splash's limits on stops, for every API; errors name stop_field, the
        # API's own field.
        if len(stop_sequences) > 4:
            raise APIError(400, f"{stop_field} must be up to four strings")
        if any(len(value) > MAX_STOP_CHARACTERS for value in stop_sequences):
            raise APIError(
                400,
                f"each of {stop_field} must be at most {MAX_STOP_CHARACTERS} "
                "characters",
            )
        # Splash does not implement logit_bias, so only an empty one (null or
        # {}) is accepted; a non-empty one is refused rather than ignored.
        if body.get("logit_bias") not in (None, {}):
            raise APIError(400, "logit_bias is not supported")
        ignore_eos = body.get("ignore_eos", False)
        if not isinstance(ignore_eos, bool):
            raise APIError(400, "ignore_eos must be a boolean")
        seed = body.get("seed", -1)
        if (
            not isinstance(seed, int)
            or isinstance(seed, bool)
            or not -(2**63) <= seed < 2**64
        ):
            raise APIError(400, "seed must be a 64-bit integer")
        # -1 asks for a random seed, and another negative one is taken as
        # its 64 bits.
        seed = secrets.randbits(64) if seed == -1 else seed % 2**64
        # -1 sets no cap; an absent or null budget takes the server's.
        budget = body.get("thinking_token_budget")
        if budget is None:
            budget = self.default_thinking_token_budget
        elif not isinstance(budget, int) or isinstance(budget, bool) or budget < -1:
            raise APIError(
                400,
                "thinking_token_budget must be a non-negative integer or -1 for no cap",
            )
        elif budget == -1:
            budget = None
        projected = self.control_vector_key is not None
        control_vector = body.get("control_vector", projected)
        if not isinstance(control_vector, bool):
            raise APIError(400, "control_vector must be a boolean")
        if control_vector and not projected:
            raise APIError(
                400, "control_vector needs a server started with --control-vector"
            )
        salt = request_fields.cache_salt(body)
        return GenerationOptions(
            wire.SamplingParameters(top_k=top_k, **numbers),
            stop_sequences,
            ignore_eos,
            seed,
            request_fields.priority(body),
            self._projected_salt(salt) if control_vector else salt,
            budget,
            control_vector,
        )

    def _output_budget(self, requested, prompt_tokens, field):
        """The output token budget requested under the API's field name. It is
        a ceiling: a request generates up to the end of the context window
        its prompt leaves, all of it when the request names no budget."""
        if len(prompt_tokens) >= self.max_context:
            raise ContextLengthError(len(prompt_tokens), self.max_context - 1)
        remaining = self.max_context - len(prompt_tokens)
        max_new = remaining if requested is None else requested
        if not isinstance(max_new, int) or isinstance(max_new, bool) or max_new <= 0:
            raise APIError(400, f"{field} must be a positive integer")
        return min(max_new, remaining)

    def _generation_job(
        self, options, prompt_tokens, max_new, deadline, flags, **fields
    ):
        """The job for a prepared prompt, with the endpoint's own fields: its
        flags are the request's own (request_fields.generation) and those its
        generation options set."""
        if options.ignore_eos:
            flags |= wire.RequestFlag.IGNORE_END_OF_SEQUENCE
        if self.control_vector_key is not None and not options.control_vector:
            flags |= wire.RequestFlag.SKIP_CONTROL_VECTOR
        return Job(
            request_id=next(self.ids),
            prompt_tokens=prompt_tokens,
            max_new_tokens=max_new,
            seed=options.seed,
            sampling=options.sampling,
            deadline=deadline,
            priority=options.priority,
            cache_salt=options.cache_salt,
            stop_sequences=options.stop_sequences,
            flags=flags,
            public_id=secrets.token_hex(16),
            **fields,
        )
