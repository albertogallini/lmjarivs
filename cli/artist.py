"""
Mark42-Artist: image-generation subagent (named for the "Prodigal Son" --
the Iron Man suit that assembles itself from flying parts, a fitting image
for "assembling a picture"). Optional and situational, unlike the fixed
six-stage pipeline -- it only runs when Mark2-Architect's own plan marks a
step as needing generated game art (see cli.architect.parse_asset_marker),
or the user asks for art directly. Never part of every squad run.

Talks to an externally-managed stable-diffusion.cpp `sd-server` process --
NOT LM Studio, which has no support for diffusion image models at all
(its entire product surface is chat-completions for autoregressive LLMs;
a diffusion U-Net/DiT denoiser is an architecturally different kind of
model). `sd-server` is llama.cpp's own sibling project -- same pure
C/C++ philosophy, GGUF-quantized models, and an HTTP server binary
directly analogous to `llama-server` -- so Mark42-Artist reuses the EXACT
SAME externally-managed-server lifecycle
(cli.agent.ensure_external_server/stop_external_server/
maybe_stop_external_server) every other external role already uses, just
pointed at `sd-server`'s binary instead of `llama-server`'s, with the
SAME one-model-at-a-time guarantee (see cli.squad._ensure_role).

`base_url` for this role is the SERVER ROOT (e.g. "http://127.0.0.1:8090"),
unlike the Coder's own base_url convention (the full "/v1/chat/completions"
endpoint it POSTs to directly via _stream_llm) -- sd-server's native async
API has several distinct paths (POST .../img_gen, GET .../jobs/{id}), so
there is no single "the" endpoint to bake into base_url the way there is
for chat completions. See cli.agent.ensure_external_server's
`health_check_url` parameter, required for this role since the default
readiness check assumes an llama-server-shaped base_url.
"""
from __future__ import annotations

import asyncio
import base64
import io
import re
from pathlib import Path

import httpx
import numpy as np
from PIL import Image, ImageFilter

from .ui import console

CODENAME = "Mark42-Artist"

_NATIVE_API_PREFIX = "/sdcpp/v1"
_DEFAULT_POLL_INTERVAL = 2.0
# Image generation is usually well under a minute once the model is warm,
# but a cold/just-started server's FIRST job can take much longer (model
# weights still being read from SSD/mmap'd in) -- generous ceiling, same
# philosophy as the Coder's own generous (unbounded) stream read timeout:
# a slow-but-progressing job is not a failure, only a genuinely stuck one
# (no status change at all) should ever time out. Bumped from an original
# 600s after a live timeout: a 1024x1024 FLUX.1-schnell job took ~28
# minutes of real sampling time on throttled/loaded hardware -- see
# _generation_size_from_brief for the OTHER half of that fix (this timeout
# alone can't rescue a job whose resolution was the real problem).
_DEFAULT_JOB_TIMEOUT = 900.0

_TERMINAL_STATUSES = {"completed", "failed", "cancelled"}

_SLUG_RE = re.compile(r"[^a-z0-9]+")
_SIZE_HINT_RE = re.compile(r"\b(\d{2,4})\s*[x×]\s*(\d{2,4})\s*(?:px)?\b", re.IGNORECASE)


def _slugify(text: str, max_len: int = 60) -> str:
    """A short, filesystem-safe filename stem derived from a creative
    brief -- e.g. "pixel-art knight sprite, 64x64" -> "pixel-art-knight-sprite-64x64".

    `max_len` MUST match architect._SYSTEM's own documented convention
    ("Mark42-Artist saves under 'assets/<slug-of-the-brief>.png' --
    derive the slug the same way... truncated to ~60 chars") -- Mark2-
    Architect predicts this exact filename for a LATER step that loads
    the asset, without having run generate() itself. Regression this
    directly fixes: diagnosed live -- this was 40, not 60, for a while;
    besides silently mispredicting filenames, it caused a genuine
    collision: two sprite briefs ("...spaceship sprite facing left,
    ...") / ("...spaceship sprite facing right, ...") are IDENTICAL for
    their first 40 characters (only "left"/"right" distinguishes them,
    appearing just past that point) -- both slugified to the exact same
    stem, so the SECOND generate() call silently overwrote the FIRST
    sprite's file on disk before anyone ever saw a problem. See
    generate()'s own collision guard below for the belt-and-suspenders
    fix on top of this -- raising max_len reduces how often two
    DIFFERENT briefs collide, it does not guarantee they never will.
    """
    slug = _SLUG_RE.sub("-", text.lower()).strip("-")
    return slug[:max_len].strip("-") or "asset"


# Appended to EVERY brief sent to sd-server -- see _key_out_chroma_key_background's
# own docstring for why a solid, known, reliably-keyable color is used instead of
# attempting to segment an arbitrary generated background after the fact.
# GREEN, not magenta: tried magenta first (the standard alternative to green,
# since it never collides with white/cyan/blue -- this project's own recurring
# sprite palette) specifically to avoid green's own collision with pale/white
# subjects (see below) -- but diagnosed live, TWICE in a row: FLUX.1-schnell at
# only 4 distilled sampling steps often doesn't actually render pure magenta at
# all, instead producing a dark red/maroon background with no green-channel
# dominance to key on whatsoever (every retry on the SAME brief repeated this,
# not one-off noise). Green IS reliably rendered close to the requested hue in
# practice -- the real, addressable problem was never the color choice itself,
# it's that a PALE/WHITE-DOMINANT sprite brief bleeds toward it during
# generation (see the function's own docstring) -- so the brief itself now
# steers away from describing a sprite as white/pale/washed-out, which is a
# fixable prompt-engineering problem, unlike an unreliably-rendered key color.
_CHROMA_KEY_SUFFIX = (
    ", isolated on a solid flat pure chroma-key green background (#00FF00), "
    "no gradient, no shadow, no vignette, no texture on the background. The subject itself should use "
    "saturated, clearly non-green colors (avoid describing it as white, pale, washed-out, or "
    "light-colored overall) so it visually separates from the green background"
)
_CHROMA_KEY_RGB = (0, 255, 0)


def _key_out_chroma_key_background(
    png_bytes: bytes, *, margin: int = 40, feather: int = 40,
) -> bytes:
    """
    FLUX (and diffusion image models generally) have no concept of alpha --
    a "transparent background" in the brief is ignored, and every generated
    sprite comes back as an OPAQUE RGB image, confirmed live by the user
    actually PLAYING the resulting game: every sprite rendered as a visible
    rectangle/square around the subject (a round ball sprite looked
    square), because BleedingEdge-Coder's code blits the saved PNG exactly
    as-is -- there is no transparency for pygame to honor.

    Several approaches were tried, diagnosed each time by inspecting
    actual generated pixel data, not just eyeballing the result:
    - A global "near-white" threshold: the generated "white" canvas is
      usually off-white/grey/beige, not pure #FFFFFF, so real background
      survived; worse, a sprite's own bright highlight (e.g. a ball's
      reflection -- the very detail the brief asked for) IS close to pure
      white, so it got erased into a transparent hole in the sprite.
    - A border flood-fill (like an image editor's contiguous "magic
      wand"): FLUX's output has soft, blurry, anti-aliased gradients
      EVERYWHERE, not a hard edge at the sprite's silhouette -- even a
      strict per-step tolerance let the fill leak straight through the
      "edge" and eat the entire sprite, at every tolerance tried.
    - A MAGENTA chroma key (tried to sidestep the green/white collision
      below): diagnosed live, TWICE in a row -- FLUX.1-schnell at only 4
      distilled sampling steps often just doesn't render pure magenta at
      all, producing a dark red/maroon background with no green-channel
      deficit to key on. Reverted; see _CHROMA_KEY_SUFFIX's own comment.
    - GREEN (the one actually in use): reliably rendered close to the
      requested hue, but diagnosed live on a mostly-white ball sprite --
      FLUX's own color bleeding pushed much of the ball's "white" body
      toward the green background hue during generation (actual saved
      pixels read ~(16, 255, 56), not white at all), so the dominance
      test correctly (by its own logic) keyed out most of the ball's
      body, leaving only a thin ring visible. Addressed at the PROMPT
      level instead of the color level: _CHROMA_KEY_SUFFIX now steers the
      brief away from describing a sprite as white/pale/washed-out. A
      subject whose own intended color still bleeds toward green despite
      that steering remains a known, inherent limitation of chroma-key
      compositing on top of a low-step diffusion render -- there is no
      real segmentation model in this pipeline to fall back on.

    The function itself is color-agnostic: a pixel is background if the
    key color's channel clearly dominates BOTH other channels (e.g. for
    green: the green channel clearly exceeds both red AND blue) by more
    than `margin`, ramped smoothly to fully opaque over `feather` units
    for an anti-aliased edge rather than a jagged cutout.

    Fully-transparent pixels also have their RGB blanked to black (not
    just alpha set to 0). Diagnosed live: Hulkbuster-Tester CHALLENGEd an
    image whose alpha channel was independently confirmed (by direct pixel
    inspection) to be ~80% correctly transparent, describing it as "a
    solid green background" -- the reviewing vision model's own image
    preprocessing doesn't composite on alpha, so it was looking at the
    RAW RGB data, which still held the original green color underneath
    every "transparent" pixel (only the alpha channel had been touched).
    Blanking fully-transparent RGB to black means an alpha-naive viewer
    (this reviewer, but also e.g. a thumbnail generator or an image tool
    that drops alpha) sees black, not the key color, everywhere the sprite
    is genuinely meant to be invisible.
    """
    img = Image.open(io.BytesIO(png_bytes)).convert("RGBA")
    arr = np.asarray(img).astype(np.int16)
    r, g, b = arr[..., 0], arr[..., 1], arr[..., 2]
    # Generic over _CHROMA_KEY_RGB: dominance is how far the two channels
    # the key color has "on" (255) exceed the one it has "off" (0) --
    # magenta (255,0,255) means r and b should dominate g.
    kr, kg, kb = _CHROMA_KEY_RGB
    on_channels = [c for c, k in ((r, kr), (g, kg), (b, kb)) if k > 128]
    off_channels = [c for c, k in ((r, kr), (g, kg), (b, kb)) if k <= 128]
    dominance = np.minimum.reduce([on - off for on in on_channels for off in off_channels])
    alpha = np.clip(255 - (dominance - margin) * (255.0 / feather), 0, 255)

    alpha_img = Image.fromarray(alpha.astype(np.uint8), mode="L")
    if feather > 0:
        alpha_img = alpha_img.filter(ImageFilter.GaussianBlur(min(feather / 10, 3)))
    final_alpha = np.asarray(alpha_img)

    out = arr.astype(np.uint8).copy()
    out[..., 3] = final_alpha
    # Blank the RGB of fully-transparent pixels -- see this function's own
    # docstring for the live regression this fixes (an alpha-naive viewer
    # seeing the original key color underneath a correctly-zeroed alpha
    # channel).
    out[final_alpha < 10, :3] = 0
    buf = io.BytesIO()
    Image.fromarray(out, mode="RGBA").save(buf, format="PNG")
    return buf.getvalue()


def _generation_size_from_brief(
    brief: str, *, long_edge: int = 512, minimum: int = 256, maximum: int = 1024, multiple: int = 16,
) -> tuple[int, int]:
    """
    Pick a generation resolution from a brief's own size hint (e.g.
    "40x80px", "64x64") -- preserving its ASPECT RATIO at a moderate,
    fast `long_edge` -- instead of either the brief's literal tiny pixel
    count (a diffusion model generating natively at 40x80 produces
    blurry, incoherent detail; these models aren't trained for sub-100px
    native output) or a single fixed 1024x1024 regardless of what was
    asked for.

    Diagnosed live: a game-sprite brief asking for "40x80px"/"30x30px"
    was generated at a hardcoded 1024x1024 default -- 16x more pixels
    than a 256x512 canvas that preserves the SAME aspect ratio -- and
    that oversized job's ~28-minute real sampling time blew past
    Mark42-Artist's own job timeout on every retry (a guaranteed, not
    probabilistic, failure: retrying the identical oversized request can
    never succeed). The coder step that loads the saved image is expected
    to pygame.transform.scale it down to whatever exact size it needs.

    Falls back to (maximum, maximum) when the brief has no parseable size
    hint at all (e.g. a background/texture brief with no explicit WxH) --
    a square canvas at the still-smaller-than-the-old-default ceiling.
    """
    m = _SIZE_HINT_RE.search(brief)
    if not m:
        return maximum, maximum
    w, h = int(m.group(1)), int(m.group(2))
    if w <= 0 or h <= 0:
        return maximum, maximum
    scale = long_edge / max(w, h)

    def snap(v: float) -> int:
        v = max(minimum, min(maximum, v))
        return int(round(v / multiple)) * multiple or multiple

    return snap(w * scale), snap(h * scale)


async def _run_sd_job(
    base_url: str, endpoint: str, payload: dict, *,
    poll_interval: float, job_timeout: float, codename: str,
) -> dict | str:
    """
    Submit one async job to an sd-server-compatible endpoint (Mark42-
    Artist's own img_gen) and poll it to completion.

    Returns the completed job's `result` dict on success (caller decodes
    whichever of `result.images[].b64_json` / `result.b64_json` applies
    to its own job kind), or a short "(... failed: ...)"-prefixed string
    on any failure -- never raises, matching every other sub-agent's own
    degrade-honestly posture (e.g. scout.gather's except Exception
    branch), so one failed asset-generation step doesn't crash the whole
    squad run; Hulkbuster-Tester's existing "no files changed on disk for
    this step" deterministic pre-check (see tester.review) already
    catches this case correctly -- a step whose job is to produce a file
    is rejected if none appeared.
    """
    try:
        async with httpx.AsyncClient(timeout=30.0) as client:
            resp = await client.post(f"{base_url}{_NATIVE_API_PREFIX}{endpoint}", json=payload)
            resp.raise_for_status()
            job = resp.json()
            poll_path = job.get("poll_url") or f"{_NATIVE_API_PREFIX}/jobs/{job['id']}"
            poll_url = poll_path if poll_path.startswith("http") else f"{base_url}{poll_path}"

            deadline = asyncio.get_event_loop().time() + job_timeout
            while True:
                status_resp = await client.get(poll_url)
                status_resp.raise_for_status()
                status = status_resp.json()
                if status.get("status") in _TERMINAL_STATUSES:
                    break
                if asyncio.get_event_loop().time() >= deadline:
                    return f"({codename} job {job.get('id', '?')} timed out after {job_timeout:.0f}s)"
                await asyncio.sleep(poll_interval)
    except Exception as e:
        return f"({codename} itself failed to run: {e})"

    if status["status"] != "completed":
        return f"({codename} job {status.get('id', '?')} {status['status']}: {status.get('error', 'no further detail')})"
    return status.get("result") or {}


#  Default Mark42-Artist example model is FLUX.1-schnell -- a DISTILLED model
# explicitly trained for few-step inference. The project's own docs
# (docs/models/flux.md's "Flux-schnell" example) run it with "--steps 4", not
# a standard model's ~20-28 -- sd-server's own generic default (examples/
# server/api.md's "defaults" block: "steps": 20) is tuned for a non-distilled
# model and is ~5x more compute than schnell needs for comparable quality.
# Diagnosed live: at the OLD 1024x1024 default resolution AND this un-set,
# generic 20-step default, one sprite took ~28 minutes of real sampling on
# this hardware -- both were fixed (see _generation_size_from_brief for the
# other half), stacking to roughly an 8x (resolution) * 5x (steps) reduction.
_DEFAULT_SAMPLE_STEPS = 4

# Qwen-Image-2.1 (and its Turbo variant) can output REAL alpha transparency
# natively -- confirmed in stable-diffusion.cpp's own docs
# (docs/models/qwen_image_2.1.md's "Alpha channel" section): the model
# decides whether to render transparency based on the PROMPT, not an
# out-of-band flag, and the official-recommended phrasing is this exact
# prefix. When a role is configured with "native_alpha": true (see
# generate()'s own docstring), this replaces _CHROMA_KEY_SUFFIX entirely --
# no background-removal post-processing is needed or run, since the model's
# own output already has a real, clean alpha channel. This sidesteps the
# whole class of bugs _key_out_chroma_key_background exists to work around
# (color bleed into the key color eating part of the subject) for any model
# that actually supports it -- FLUX does not, hence that function still
# exists for roles that need it.
_NATIVE_ALPHA_PREFIX = (
    "This is an RGBA image with transparency. "
)
_NATIVE_ALPHA_SUFFIX = (
    " The image has alpha channel and the background is transparent."
)


def _merge_sample_params(sample_steps: int, generation_params: dict | None) -> dict:
    """
    Build the `sample_params` object sent to sd-server: starts from the
    simple `{"sample_steps": N}` every model understands, then deep-merges
    `generation_params` (see generate()'s own docstring) on top -- letting
    a role's --model-config entry supply anything the native async API
    accepts under sample_params (examples/server/api.md's "Field Mapping
    Summary": custom_sigmas, guidance.txt_cfg, scheduler, sample_method,
    etc.) without cli.artist needing per-model knowledge of those fields.
    A `generation_params` that itself sets "sample_steps" or
    "custom_sigmas" overrides the default outright -- per the server's own
    docs, an explicit custom_sigmas array determines step count on its
    own (its length minus one), so forcing the unrelated default
    "sample_steps" alongside it would just be confusing, not functional.
    """
    merged: dict = {"sample_steps": sample_steps}
    if generation_params:
        if "custom_sigmas" in generation_params and "sample_steps" not in generation_params:
            merged.pop("sample_steps", None)
        for key, value in generation_params.items():
            if isinstance(value, dict) and isinstance(merged.get(key), dict):
                merged[key] = {**merged[key], **value}
            else:
                merged[key] = value
    return merged


async def generate(
    brief: str, root: Path, *, base_url: str,
    width: int | None = None, height: int | None = None,
    sample_steps: int = _DEFAULT_SAMPLE_STEPS,
    generation_params: dict | None = None, native_alpha: bool = False,
    poll_interval: float = _DEFAULT_POLL_INTERVAL, job_timeout: float = _DEFAULT_JOB_TIMEOUT,
) -> str:
    """
    Generate one image from `brief` via an externally-managed sd-server
    (see cli.agent.ensure_external_server -- `base_url` is this role's own
    server root, resolved the same way as every other external role via
    cli.squad._role_base_url). Saves the result under
    `<root>/assets/<slug-of-brief>.png` and returns its path RELATIVE to
    root (so it folds straight into a later coder step's task text, e.g.
    "load assets/pixel-art-knight-sprite.png"). Never raises -- see
    _run_sd_job's own docstring for its failure-reporting contract.

    `width`/`height` default to None -- resolution is then picked from
    `brief`'s own size hint via _generation_size_from_brief (see its
    docstring), not a single fixed value regardless of what was asked
    for. Pass both explicitly to override. `sample_steps` defaults to
    _DEFAULT_SAMPLE_STEPS (see its own docstring for why 4, not sd-server's
    generic default) -- pass a higher value for a non-distilled model that
    actually needs more steps for good quality; ignored when
    `generation_params` supplies its own `custom_sigmas`.

    `generation_params` (see cli.squad._role_generation_params, sourced
    from --model-config's per-role "generation_params" object) is merged
    into the request's `sample_params` -- e.g. a Turbo model's fixed sigma
    schedule and CFG value: {"custom_sigmas": [1.0, 0.978453, ..., 0.0],
    "guidance": {"txt_cfg": 1.0}}. Model-specific sampling knowledge lives
    entirely in --model-config, never hardcoded here.

    `native_alpha` (see cli.squad._role_native_alpha) switches from the
    chroma-key workaround (_CHROMA_KEY_SUFFIX + post-generation background
    removal) to the model's own real alpha-channel output, for a model
    that genuinely supports it (see _NATIVE_ALPHA_PREFIX's own comment) --
    no chroma-key artifacts, no color-bleed-into-background failure mode,
    because there's no background color to remove in the first place.
    """
    if width is None or height is None:
        hint_w, hint_h = _generation_size_from_brief(brief)
        width = width if width is not None else hint_w
        height = height if height is not None else hint_h
    console.print(f"  [dim]{CODENAME} generating: {brief[:80]}{'…' if len(brief) > 80 else ''} "
                  f"({width}x{height})[/]")
    # The chroma-key suffix / native-alpha wrapping is applied only to the
    # PROMPT sent to sd-server -- the original `brief` (without it) is
    # still what's slugified into the filename below, so filenames stay
    # short and readable.
    prompt = (f"{_NATIVE_ALPHA_PREFIX}{brief}{_NATIVE_ALPHA_SUFFIX}" if native_alpha
              else brief + _CHROMA_KEY_SUFFIX)
    payload = {
        "prompt": prompt, "width": width, "height": height, "output_format": "png",
        "sample_params": _merge_sample_params(sample_steps, generation_params),
    }
    result = await _run_sd_job(base_url, "/img_gen", payload,
                               poll_interval=poll_interval, job_timeout=job_timeout, codename=CODENAME)
    if isinstance(result, str):
        console.print(f"  [bold red]{CODENAME}: {result}[/]")
        return result

    images = result.get("images") or []
    if not images:
        msg = f"({CODENAME} completed with no image in the result)"
        console.print(f"  [bold red]{msg}[/]")
        return msg

    assets_dir = root / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)
    out_path = assets_dir / f"{_slugify(brief)}.{result.get('output_format', 'png')}"
    raw = base64.b64decode(images[0]["b64_json"])
    if out_path.suffix.lower() == ".png" and not native_alpha:
        # Key out the chroma-key background into real alpha -- see
        # _key_out_chroma_key_background's own docstring for why this is
        # needed at all (FLUX has no alpha concept; "transparent
        # background" in the brief is otherwise silently ignored) and why
        # a forced solid color + color-dominance key, not segmentation,
        # is the approach that actually works. Best-effort: an unexpected/
        # corrupt image falls back to the raw bytes rather than losing the
        # whole asset over a cosmetic step. Skipped entirely under
        # native_alpha -- the model's own output already has real alpha,
        # running this would at best be a no-op and at worst corrupt a
        # legitimately-transparent pixel that happens to look key-colored.
        try:
            raw = _key_out_chroma_key_background(raw)
        except Exception:
            pass
    out_path.write_bytes(raw)

    rel_path = str(out_path.relative_to(root))
    console.print(f"  [dim green]{CODENAME}: saved {rel_path}[/]")
    return rel_path
