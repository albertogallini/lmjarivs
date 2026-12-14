"""
EDITH-Animator: video-generation subagent (named for E.D.I.T.H. --
"Even Dead I'm The Hero", the Stark-built visual/AR system from
Spider-Man: Far From Home -- fitting for "video/visual processing", the
same way FRIDAY-Spec already borrows a Stark-AI name rather than a suit
nickname). Optional and situational, exactly like Mark42-Artist (see
cli.artist, whose module docstring covers the shared backend/lifecycle
rationale in full) -- only runs when Mark2-Architect's own plan marks a
step as needing generated/animated video (see
cli.architect.parse_asset_marker), or the user asks for it directly.

Also capable of image-to-video: given an existing image file (one
Mark42-Artist just produced this run, or one the user attached), animates
it instead of generating from text alone -- sd-server's native API
accepts this as the `init_image` field (same field name used for
img2img on the image-generation side).
"""
from __future__ import annotations

import base64
from pathlib import Path

from . import artist  # reuses artist._run_sd_job/_slugify -- same shared sd-server job protocol
from .ui import console

CODENAME = "EDITH-Animator"

_DEFAULT_POLL_INTERVAL = 2.0
# Video generation is substantially heavier than a single image -- same
# generous-ceiling philosophy as artist.py's own job timeout, just larger
# since a multi-frame job legitimately takes longer.
_DEFAULT_JOB_TIMEOUT = 1200.0


async def animate(
    brief: str, root: Path, *, base_url: str,
    source_image: str | None = None,
    width: int = 832, height: int = 480, video_frames: int = 33, fps: int = 16,
    poll_interval: float = _DEFAULT_POLL_INTERVAL, job_timeout: float = _DEFAULT_JOB_TIMEOUT,
) -> str:
    """
    Generate one video from `brief` via an externally-managed sd-server
    (see cli.agent.ensure_external_server -- `base_url` is this role's own
    server root, same convention as cli.artist.generate). `source_image`,
    when given, is a path RELATIVE TO root to an existing image file to
    animate (image-to-video) -- e.g. one cli.artist.generate just produced
    this run (see cli.architect.parse_asset_marker's "source=" field);
    without it, falls back to text-to-video from `brief` alone.

    Saves the result under `<root>/assets/<slug-of-brief>.<ext>` and
    returns its path RELATIVE to root. Never raises -- see
    artist._run_sd_job's own docstring for the failure-reporting contract
    this shares with Mark42-Artist.
    """
    console.print(f"  [dim]{CODENAME} animating: {brief[:80]}{'…' if len(brief) > 80 else ''}[/]")
    payload = {
        "prompt": brief, "width": width, "height": height,
        "video_frames": video_frames, "fps": fps, "output_format": "webm",
    }
    if source_image:
        full = root / source_image
        try:
            mime = "image/png" if full.suffix.lower() == ".png" else "image/jpeg"
            b64 = base64.b64encode(full.read_bytes()).decode()
            payload["init_image"] = f"data:{mime};base64,{b64}"
        except OSError as e:
            msg = f"({CODENAME}: could not read source image {source_image}: {e})"
            console.print(f"  [bold red]{msg}[/]")
            return msg

    result = await artist._run_sd_job(base_url, "/vid_gen", payload,
                                       poll_interval=poll_interval, job_timeout=job_timeout, codename=CODENAME)
    if isinstance(result, str):
        console.print(f"  [bold red]{CODENAME}: {result}[/]")
        return result

    video_b64 = result.get("b64_json")
    if not video_b64:
        msg = f"({CODENAME} completed with no video in the result)"
        console.print(f"  [bold red]{msg}[/]")
        return msg

    assets_dir = root / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)
    ext = result.get("output_format", "webm")
    out_path = assets_dir / f"{artist._slugify(brief)}.{ext}"
    out_path.write_bytes(base64.b64decode(video_b64))

    rel_path = str(out_path.relative_to(root))
    console.print(f"  [dim green]{CODENAME}: saved {rel_path}[/]")
    return rel_path
