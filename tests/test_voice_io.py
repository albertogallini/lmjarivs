"""
Unit tests for cli.voice_io.detect_voice_id -- picking an Italian vs.
English Piper voice model based on the reply text's own language, so an
Italian reply is read with an Italian accent instead of the English
voice model's accent on Italian words -- and for synthesize_listen_chime,
the short audio cue played when Jarvis starts listening.

Run with: python -m pytest tests/test_voice_io.py -v
"""
import wave
from io import BytesIO

from cli import voice_io


class TestDetectVoiceId:
    def test_italian_reply_picks_the_italian_voice(self):
        assert voice_io.detect_voice_id(
            "Ciao! Come stai oggi? Spero che tutto vada bene, grazie mille."
        ) == voice_io.VOICE_IDS_BY_LANG["it"]

    def test_english_reply_picks_the_default_english_voice(self):
        assert voice_io.detect_voice_id(
            "Hello! How are you today? I hope everything is going well, thanks."
        ) == voice_io.DEFAULT_VOICE_ID

    def test_short_ambiguous_text_falls_back_to_default(self):
        assert voice_io.detect_voice_id("ok") == voice_io.DEFAULT_VOICE_ID
        assert voice_io.detect_voice_id("42") == voice_io.DEFAULT_VOICE_ID

    def test_empty_or_none_falls_back_to_default(self):
        assert voice_io.detect_voice_id("") == voice_io.DEFAULT_VOICE_ID
        assert voice_io.detect_voice_id(None) == voice_io.DEFAULT_VOICE_ID

    def test_a_tie_falls_back_to_default(self):
        # "no" and "si"/"la" collide with real words in both languages --
        # make sure an exact tie doesn't spuriously pick Italian.
        assert voice_io.detect_voice_id("a a a the the the") == voice_io.DEFAULT_VOICE_ID


class TestSynthesizeListenChime:
    def test_returns_valid_short_mono_wav_bytes(self):
        wav_bytes = voice_io.synthesize_listen_chime()
        assert wav_bytes
        with wave.open(BytesIO(wav_bytes), "rb") as w:
            assert w.getnchannels() == 1
            assert w.getsampwidth() == 2
            duration = w.getnframes() / w.getframerate()
            # two short notes plus a small gap -- comfortably under half a
            # second, so it never delays the user from starting to talk
            assert 0.1 < duration < 0.5

    def test_is_deterministic(self):
        assert voice_io.synthesize_listen_chime() == voice_io.synthesize_listen_chime()
