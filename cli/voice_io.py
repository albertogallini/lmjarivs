"""
Voice I/O for jarvis-code's assistant mode: push-to-talk microphone
capture + offline speech-to-text (mlx-whisper) + offline text-to-speech
(Piper, reusing the voice models already downloaded for the sibling
`gdocr` project rather than re-downloading 60MB+ files) + playback.

Everything here is offline/local except the HF Hub download the first
time a given Whisper model is used (cached afterward under
~/.cache/huggingface).
"""
from __future__ import annotations

import io
import os
import re
import subprocess
import time
import wave
from pathlib import Path

# mlx_whisper's first (and every cache-check) call touches huggingface_hub,
# which prints "Fetching N files"/"Reconstruction complete"/"Download
# complete" tqdm progress bars straight to stdout even when everything is
# already cached -- diagnosed live: since voice transcription runs
# in-process (unlike the orb/shell windows, which are separate
# subprocesses jarvis_code.py can redirect), this leaked directly into
# the shared terminal the user types into. Must be set before mlx_whisper
# is ever imported/used.
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")

# Reuse gdocr's already-downloaded Piper voice models instead of
# duplicating 60MB+ .onnx files in this repo.
_GDOCR_VOICES_DIR = Path.home() / "pythonprj" / "gdocr" / "voices"
DEFAULT_VOICE_ID = "en_US-amy-medium"

# Jarvis replies in whatever language the conversation is in -- reading an
# Italian reply with the English voice model gave it an English accent on
# Italian words. gdocr's voices/ directory already has an Italian model
# (it_IT-paola-medium) sitting unused; detect_voice_id picks it when the
# REPLY TEXT itself (not the user's own language) looks Italian.
VOICE_IDS_BY_LANG = {"en": "en_US-amy-medium", "it": "it_IT-paola-medium"}

# High-frequency closed-class words (articles, prepositions, pronouns,
# common verb forms) -- these differ sharply between the two languages, so
# even a short reply has enough of them to call it reliably without
# pulling in a language-detection dependency.
_IT_WORDS = {
    "il", "lo", "la", "gli", "le", "un", "uno", "una", "di", "da", "del",
    "dello", "della", "dei", "degli", "delle", "nel", "nella", "sul",
    "sulla", "al", "alla", "ai", "alle", "col", "che", "chi", "cui",
    "come", "dove", "quando", "perche", "perché", "anche", "piu", "più",
    "meno", "molto", "poco", "tutto", "tutti", "tutte", "questo", "questa",
    "questi", "queste", "quello", "quella", "suo", "sua", "loro", "nostro",
    "vostro", "mio", "mia", "tua", "tuo", "essere", "avere", "sono", "sei",
    "siamo", "siete", "ho", "hai", "ha", "abbiamo", "avete", "hanno",
    "sarebbe", "puoi", "posso", "puo", "può", "devo", "devi", "deve",
    "grazie", "prego", "ciao", "buongiorno", "buonasera", "oggi", "ieri",
    "domani", "cosa", "qui", "qua", "li", "lì", "non", "si", "sì", "con",
    "per", "tra", "fra", "ma", "pero", "però", "quindi", "allora", "ecco",
}
_EN_WORDS = {
    "the", "a", "an", "is", "are", "of", "to", "in", "on", "for", "with",
    "that", "this", "these", "those", "it", "you", "your", "he", "she",
    "we", "they", "not", "be", "been", "have", "has", "had", "do", "does",
    "did", "will", "would", "can", "could", "should", "what", "where",
    "when", "why", "how", "today", "yesterday", "tomorrow", "thanks",
    "please", "hello", "here", "there", "and", "or", "but", "so", "then",
    "yes", "no", "sure", "okay", "ok",
}
_WORD_RE = re.compile(r"[a-zA-ZàèéìòùÀÈÉÌÒÙ]+")


def detect_voice_id(text: str) -> str:
    """
    Pick the Piper voice whose language best matches `text` -- compares
    counts of high-frequency Italian vs. English closed-class words.
    Falls back to DEFAULT_VOICE_ID (English) when there isn't enough
    signal either way (very short text, or a tie) rather than guessing.
    """
    words = [w.lower() for w in _WORD_RE.findall(text or "")]
    it_count = sum(1 for w in words if w in _IT_WORDS)
    en_count = sum(1 for w in words if w in _EN_WORDS)
    if it_count > en_count:
        return VOICE_IDS_BY_LANG["it"]
    return DEFAULT_VOICE_ID


WHISPER_MODEL = "mlx-community/whisper-large-v3-turbo"  # fast + accurate, good fit for short commands

_piper_cache: dict = {}


def _load_piper_voice(voice_id: str):
    from piper import PiperVoice
    if voice_id not in _piper_cache:
        model_path = _GDOCR_VOICES_DIR / f"{voice_id}.onnx"
        if not model_path.is_file():
            raise RuntimeError(
                f"Piper voice model not found: {model_path}. "
                f"See {_GDOCR_VOICES_DIR}/README.md to download it."
            )
        _piper_cache[voice_id] = PiperVoice.load(str(model_path))
    return _piper_cache[voice_id]


def synthesize_speech(text: str, voice_id: str = DEFAULT_VOICE_ID, rate: float = 1.0) -> bytes:
    """Return WAV bytes for `text`, spoken by the given Piper voice."""
    from piper import SynthesisConfig
    text = text.strip()
    if not text:
        return b""
    voice = _load_piper_voice(voice_id)
    syn_config = SynthesisConfig(length_scale=1.0 / max(0.5, min(2.0, rate)))
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav_file:
        voice.synthesize_wav(text, wav_file, syn_config=syn_config)
    return buffer.getvalue()


def play_wav_bytes(wav_bytes: bytes, on_amplitude=None) -> None:
    """
    Play WAV audio through the speakers (blocking) via macOS's built-in
    `afplay` -- no extra audio-output dependency needed (sounddevice/
    portaudio aren't installed on this machine and would need a brew
    install this code shouldn't do on its own).

    `on_amplitude`, if given, is called repeatedly with a 0.0-1.0 RMS
    amplitude estimate while audio plays (coarse, polled from the WAV
    data itself on a fixed clock, not true real-time metering) -- used to
    drive the orb window's "speaking" animation.
    """
    if not wav_bytes:
        return
    import tempfile
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp.write(wav_bytes)
        path = tmp.name
    try:
        if on_amplitude is None:
            subprocess.run(["afplay", path], check=False)
            return
        _play_with_amplitude_callback(path, wav_bytes, on_amplitude)
    finally:
        try:
            os.unlink(path)
        except OSError:
            pass


def synthesize_listen_chime() -> bytes:
    """
    A short, soft two-note ascending chime (~200ms) -- played right when
    Jarvis actually starts listening, so there's a clear, pleasant cue
    for when the user can start talking, instead of them having to guess
    whether the mic is live yet. Synthesized directly with numpy (already
    a project dependency) rather than shipping an audio asset file.
    """
    import numpy as np
    sample_rate = 22050

    def _tone(freq: float, duration: float, amplitude: float = 0.25) -> "np.ndarray":
        n = int(sample_rate * duration)
        t = np.arange(n) / sample_rate
        tone = np.sin(2 * np.pi * freq * t)
        fade_n = max(1, int(sample_rate * 0.01))  # 10ms fade in/out avoids audible clicks
        envelope = np.ones(n)
        envelope[:fade_n] = np.linspace(0, 1, fade_n)
        envelope[-fade_n:] = np.linspace(1, 0, fade_n)
        return tone * envelope * amplitude

    note1 = _tone(880.0, 0.09)   # A5
    note2 = _tone(1174.0, 0.11)  # D6
    gap = np.zeros(int(sample_rate * 0.015))
    samples = np.concatenate([note1, gap, note2])
    pcm = (samples * 32767).astype(np.int16)

    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(pcm.tobytes())
    return buffer.getvalue()


def _chunk_rms(chunk: bytes, sampwidth: int) -> float:
    """16-bit PCM RMS amplitude, 0..32768 range. `audioop` (the stdlib's
    old way to do this) was removed in Python 3.13 (PEP 594) -- numpy is
    already a project dependency, so use it instead."""
    import numpy as np
    if sampwidth != 2 or not chunk:
        return 0.0
    samples = np.frombuffer(chunk, dtype="<i2").astype(np.float64)
    if samples.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(samples * samples)))


def _play_with_amplitude_callback(path: str, wav_bytes: bytes, on_amplitude) -> None:
    import threading
    import time

    proc = subprocess.Popen(["afplay", path])

    with wave.open(io.BytesIO(wav_bytes), "rb") as w:
        framerate = w.getframerate()
        sampwidth = w.getsampwidth()
        nframes = w.getnframes()
        frames = w.readframes(nframes)

    chunk_dur = 0.08  # seconds per amplitude sample -- smooth enough for a pulsing orb
    chunk_frames = max(1, int(framerate * chunk_dur))
    chunk_bytes = chunk_frames * sampwidth

    def _pump():
        t0 = time.monotonic()
        offset = 0
        while proc.poll() is None:
            elapsed = time.monotonic() - t0
            target_offset = int(elapsed / chunk_dur) * chunk_bytes
            if target_offset < len(frames):
                chunk = frames[target_offset:target_offset + chunk_bytes]
                if chunk:
                    rms = _chunk_rms(chunk, sampwidth)
                    on_amplitude(min(1.0, rms / 12000.0))
            time.sleep(chunk_dur)
            offset = target_offset
        on_amplitude(0.0)

    t = threading.Thread(target=_pump, daemon=True)
    t.start()
    proc.wait()
    t.join(timeout=1.0)


class MicRecorder:
    """
    Microphone recorder via ffmpeg's avfoundation input, streaming raw PCM
    over a pipe (not writing to a file) specifically so the audio can be
    monitored sample-chunk-by-chunk in real time -- no portaudio/
    sounddevice dependency needed (not installed on this machine, and
    installing it isn't this code's call to make).

    Per the user's explicit request: a real speaking-agent flow -- click
    the toggle once to start, just talk, and it auto-detects when you've
    finished (a run of silence after real speech was heard) rather than
    requiring a second click to mark the end of the utterance.

    Usage: `rec = MicRecorder(); rec.start(); path = rec.record_until_silence()`.
    """
    DEVICE = ":0"  # see cli.jarvis_code's --mic-device if this needs overriding later
    SAMPLE_RATE = 16000
    CHUNK_SEC = 0.1
    SPEECH_RMS_THRESHOLD = 450  # tuned empirically against this mic/room; see record_until_silence
    MIN_SPEECH_SEC = 0.4        # ignore a single short blip as "speech" before allowing silence to end it
    SILENCE_SEC = 1.3           # how long a run of quiet means "done talking"
    MAX_DURATION_SEC = 25.0     # safety cutoff regardless of VAD, so a stuck/noisy mic can't hang forever

    def __init__(self, device: str | None = None):
        self._device = device or self.DEVICE
        self._proc: subprocess.Popen | None = None

    def start(self) -> None:
        self._proc = subprocess.Popen(
            ["ffmpeg", "-y", "-f", "avfoundation", "-i", self._device,
             "-ar", str(self.SAMPLE_RATE), "-ac", "1", "-f", "s16le", "-"],
            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
        )

    def record_until_silence(self, on_amplitude=None) -> str:
        """
        Blocking (call via asyncio.to_thread) -- reads raw PCM chunks from
        ffmpeg's stdout, tracking a simple energy-based voice-activity
        state machine: once real speech is heard, a run of SILENCE_SEC
        quiet ends the recording automatically. Returns a path to a
        proper WAV file built from the collected samples.

        `on_amplitude`, if given, is called with each chunk's 0.0-1.0 RMS
        estimate -- same shape as play_wav_bytes's own callback, so the
        caller can drive the orb's "listening" pulse the same way it
        already drives "speaking".

        Raises RuntimeError if essentially nothing was captured (mic
        never opened, or stayed silent the whole time) -- callers should
        treat that as "nothing heard, try again", not a crash.
        """
        if self._proc is None:
            raise RuntimeError("MicRecorder.record_until_silence() called before start()")
        chunk_bytes = int(self.SAMPLE_RATE * self.CHUNK_SEC) * 2  # 16-bit mono

        all_bytes = bytearray()
        speech_elapsed = 0.0
        silence_elapsed = 0.0
        total_elapsed = 0.0

        try:
            while True:
                chunk = self._proc.stdout.read(chunk_bytes)
                if not chunk:
                    break  # ffmpeg exited/died -- stop with whatever was captured
                all_bytes.extend(chunk)
                total_elapsed += self.CHUNK_SEC

                rms = _chunk_rms(chunk, 2)
                if on_amplitude:
                    on_amplitude(min(1.0, rms / 3000.0))

                if rms >= self.SPEECH_RMS_THRESHOLD:
                    speech_elapsed += self.CHUNK_SEC
                    silence_elapsed = 0.0
                else:
                    silence_elapsed += self.CHUNK_SEC

                if speech_elapsed >= self.MIN_SPEECH_SEC and silence_elapsed >= self.SILENCE_SEC:
                    break
                if total_elapsed >= self.MAX_DURATION_SEC:
                    break
        finally:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self._proc.kill()
            self._proc = None

        if speech_elapsed < self.MIN_SPEECH_SEC:
            raise RuntimeError("no speech was detected (mic may not have had time to start, or stayed silent)")

        import tempfile
        fd, path = tempfile.mkstemp(suffix=".wav")
        os.close(fd)
        with wave.open(path, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(self.SAMPLE_RATE)
            w.writeframes(bytes(all_bytes))
        return path


def transcribe(wav_path: str, model: str = WHISPER_MODEL, language: str | None = "en") -> str:
    """
    Offline speech-to-text via mlx-whisper (Apple Silicon only).

    Regression this directly fixes: diagnosed live -- leaving mlx-whisper
    to auto-detect the spoken language (the default when `language` is
    None) misfired on a short, real "Hello how are you?" clip, guessing
    Arabic and transcribing something else entirely in Arabic script.
    Whisper's language auto-detection runs on just the first ~30s (here,
    the WHOLE short clip) and is genuinely unreliable on brief, ambiguous
    audio. Defaulting to English (what this assistant's own replies and
    every voice-mode interaction so far have been) removes that failure
    mode entirely for the common case; pass language=None explicitly to
    restore auto-detection for a genuinely multilingual setup.
    """
    import mlx_whisper
    result = mlx_whisper.transcribe(wav_path, path_or_hf_repo=model, language=language)
    return (result.get("text") or "").strip()
