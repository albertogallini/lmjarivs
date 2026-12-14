"""
Unit tests for cli.animator (EDITH-Animator) -- video generation (text-to-
video, and image-to-video via an existing source image) against an
externally-managed stable-diffusion.cpp sd-server, reusing
cli.artist._run_sd_job's shared job-submission/poll protocol.

Run with: python -m pytest tests/test_animator.py -v
"""
import asyncio
import base64
import sys
from pathlib import Path

sys.path.insert(0, ".")

from cli import animator, artist


# A 1x1 transparent PNG, base64-encoded -- used both as a fake "existing
# source image" on disk and as a fake "generated video" payload (content
# doesn't matter for these tests, only that bytes round-trip correctly).
_TINY_PNG_B64 = (
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY"
    "42YAAAAASUVORK5CYII="
)


def _fake_client(monkeypatch, *, job_status_sequence, poll_url="/sdcpp/v1/jobs/vid123"):
    calls = []

    class FakeResponse:
        def __init__(self, body):
            self._body = body
        def raise_for_status(self):
            pass
        def json(self):
            return self._body

    statuses = list(job_status_sequence)

    class FakeClient:
        async def __aenter__(self): return self
        async def __aexit__(self, *a): return False

        async def post(self, url, json=None):
            calls.append(("POST", url, json))
            return FakeResponse({"id": "vid123", "kind": "vid_gen", "status": "queued",
                                  "poll_url": poll_url})

        async def get(self, url):
            calls.append(("GET", url, None))
            body = statuses.pop(0) if statuses else {"status": "completed"}
            return FakeResponse(body)

    monkeypatch.setattr(artist.httpx, "AsyncClient", lambda *a, **kw: FakeClient())
    return calls


class TestAnimateTextToVideo:
    def test_animate_saves_the_decoded_video_and_returns_a_relative_path(self, tmp_path, monkeypatch):
        calls = _fake_client(monkeypatch, job_status_sequence=[
            {"status": "generating"},
            {"status": "completed", "result": {
                "output_format": "webm", "mime_type": "video/webm",
                "fps": 16, "frame_count": 33, "b64_json": _TINY_PNG_B64,
            }},
        ])
        real_sleep = asyncio.sleep
        monkeypatch.setattr(artist.asyncio, "sleep", lambda *a, **kw: real_sleep(0))

        rel_path = asyncio.run(animator.animate(
            "a cat walking through a rainy alley", tmp_path, base_url="http://127.0.0.1:8091",
            poll_interval=0.0,
        ))

        assert rel_path == "assets/a-cat-walking-through-a-rainy-alley.webm"
        saved = tmp_path / rel_path
        assert saved.read_bytes() == base64.b64decode(_TINY_PNG_B64)
        assert calls[0][0] == "POST"
        assert calls[0][1] == "http://127.0.0.1:8091/sdcpp/v1/vid_gen"
        # No init_image for a plain text-to-video request.
        assert "init_image" not in calls[0][2]

    def test_job_failure_is_reported_not_raised(self, tmp_path, monkeypatch):
        _fake_client(monkeypatch, job_status_sequence=[
            {"status": "failed", "id": "vid123", "error": "unsupported resolution"},
        ])
        real_sleep = asyncio.sleep
        monkeypatch.setattr(artist.asyncio, "sleep", lambda *a, **kw: real_sleep(0))

        result = asyncio.run(animator.animate(
            "a doomed clip", tmp_path, base_url="http://127.0.0.1:8091", poll_interval=0.0))

        assert "failed" in result
        assert "unsupported resolution" in result

    def test_completed_with_no_video_is_reported_not_raised(self, tmp_path, monkeypatch):
        _fake_client(monkeypatch, job_status_sequence=[
            {"status": "completed", "result": {"output_format": "webm"}},
        ])
        real_sleep = asyncio.sleep
        monkeypatch.setattr(artist.asyncio, "sleep", lambda *a, **kw: real_sleep(0))

        result = asyncio.run(animator.animate(
            "a clip", tmp_path, base_url="http://127.0.0.1:8091", poll_interval=0.0))

        assert "no video" in result


class TestAnimateImageToVideo:
    def test_source_image_is_attached_as_init_image(self, tmp_path, monkeypatch):
        """The core 'animate an existing image' requirement -- the source
        file's bytes must be base64-encoded into the request's
        init_image field, not just referenced by path."""
        (tmp_path / "assets").mkdir()
        source = tmp_path / "assets" / "knight.png"
        source.write_bytes(base64.b64decode(_TINY_PNG_B64))

        calls = _fake_client(monkeypatch, job_status_sequence=[
            {"status": "completed", "result": {
                "output_format": "webm", "b64_json": _TINY_PNG_B64,
            }},
        ])
        real_sleep = asyncio.sleep
        monkeypatch.setattr(artist.asyncio, "sleep", lambda *a, **kw: real_sleep(0))

        rel_path = asyncio.run(animator.animate(
            "idle breathing animation", tmp_path, base_url="http://127.0.0.1:8091",
            source_image="assets/knight.png", poll_interval=0.0,
        ))

        assert rel_path == "assets/idle-breathing-animation.webm"
        sent_payload = calls[0][2]
        assert "init_image" in sent_payload
        assert sent_payload["init_image"].startswith("data:image/png;base64,")
        decoded = base64.b64decode(sent_payload["init_image"].split(",", 1)[1])
        assert decoded == base64.b64decode(_TINY_PNG_B64)

    def test_missing_source_image_is_reported_not_raised(self, tmp_path):
        result = asyncio.run(animator.animate(
            "idle animation", tmp_path, base_url="http://127.0.0.1:8091",
            source_image="assets/does_not_exist.png", poll_interval=0.0,
        ))
        assert "could not read source image" in result
