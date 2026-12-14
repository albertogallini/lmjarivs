"""
Mark42-Artist: image-generation subagent (named for the "Prodigal Son" --
the Iron Man suit that assembles itself from flying parts, a fitting image
for "assembling a picture"). Optional and situational, unlike the fixed
six-stage pipeline -- it only runs when Mark2-Architect's own plan marks a
step as needing generated game art (see cli.architect.parse_asset_marker),
or the user asks for art directly. Never part of every squad run.

Talks to an externally-managed stable-diffusion.cpp `sd-server` process --
NOT LM Studio, which has no support for diffusion image/video models at
all (its entire product surface is chat-completions for autoregressive
LLMs; a diffusion U-Net/DiT denoiser is an architecturally different kind
of model). `sd-server` is llama.cpp's own sibling project -- same pure
C/C++ philosophy, GGUF-quantized models, and an HTTP server binary
directly analogous to `llama-server` -- so Mark42-Artist (and
EDITH-Animator, see cli.animator) reuse the EXACT SAME externally-managed-
server lifecycle (cli.agent.ensure_external_server/stop_external_server/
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


def _slugify(text: str, max_len: int = 40) -> str:
    """A short, filesystem-safe filename stem derived from a creative
    brief -- e.g. "pixel-art knight sprite, 64x64" -> "pixel-art-knight-sprite-64x64"."""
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
    Submit one async job to an sd-server-compatible endpoint (shared by
    Mark42-Artist's img_gen and EDITH-Animator's vid_gen -- see
    cli.animator, which calls this directly) and poll it to completion.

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


async def generate(
    brief: str, root: Path, *, base_url: str,
    width: int | None = None, height: int | None = None,
    sample_steps: int = _DEFAULT_SAMPLE_STEPS,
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
    _run_sd_job's own docstring for the failure-reporting contract this
    shares with EDITH-Animator.

    `width`/`height` default to None -- resolution is then picked from
    `brief`'s own size hint via _generation_size_from_brief (see its
    docstring), not a single fixed value regardless of what was asked
    for. Pass both explicitly to override. `sample_steps` defaults to
    _DEFAULT_SAMPLE_STEPS (see its own docstring for why 4, not sd-server's
    generic default) -- pass a higher value for a non-distilled model that
    actually needs more steps for good quality.
    """
    if width is None or height is None:
        hint_w, hint_h = _generation_size_from_brief(brief)
        width = width if width is not None else hint_w
        height = height if height is not None else hint_h
    console.print(f"  [dim]{CODENAME} generating: {brief[:80]}{'…' if len(brief) > 80 else ''} "
                  f"({width}x{height}, {sample_steps} steps)[/]")
    # _CHROMA_KEY_SUFFIX is appended only to the PROMPT sent to sd-server --
    # the original `brief` (without it) is still what's slugified into the
    # filename below, so filenames stay short and readable.
    payload = {
        "prompt": brief + _CHROMA_KEY_SUFFIX, "width": width, "height": height,
        "output_format": "png", "sample_params": {"sample_steps": sample_steps},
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
    if out_path.suffix.lower() == ".png":
        # Key out the chroma-key background into real alpha -- see
        # _key_out_chroma_key_background's own docstring for why this is
        # needed at all (FLUX has no alpha concept; "transparent
        # background" in the brief is otherwise silently ignored) and why
        # a forced solid color + color-dominance key, not segmentation,
        # is the approach that actually works. Best-effort: an unexpected/
        # corrupt image falls back to the raw bytes rather than losing the
        # whole asset over a cosmetic step.
        try:
            raw = _key_out_chroma_key_background(raw)
        except Exception:
            pass
    out_path.write_bytes(raw)

    rel_path = str(out_path.relative_to(root))
    console.print(f"  [dim green]{CODENAME}: saved {rel_path}[/]")
    return rel_path
