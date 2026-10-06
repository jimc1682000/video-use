"""Local ASR backend that emits the same `{"words": [...]}` shape as ElevenLabs Scribe.

Selected by transcribe.py when VIDEO_USE_ASR=local (or no ELEVENLABS_API_KEY is set).

Env:
  VIDEO_USE_ASR_ENGINE   whisper (default) | qwen3
  VIDEO_USE_ASR_MODEL    mlx-whisper repo/path, or Qwen3-ASR model path
  VIDEO_USE_ASR_ALIGNER  Qwen3-ForcedAligner path (qwen3 engine only)
  VIDEO_USE_ASR_PROMPT   initial prompt for whisper (default: filler-laden prompt so
                         fillers are kept instead of normalized away)

Local Whisper tends to drop fillers, which this skill relies on. Two mitigations:
  1. a filler-laden initial prompt (whisper engine);
  2. VAD gap tagging: voiced stretches (silero-vad) with no transcribed word longer
     than GAP_MIN_S become `audio_event` entries "(filler?)", so the editor still sees
     them as cut candidates even when the ASR swallowed the word.
"""

from __future__ import annotations

import os
from pathlib import Path

DEFAULT_PROMPT = "嗯，那個，就是，呃，然後……對啊，喔。欸，我覺得，啊，就是說，嗯。"
GAP_MIN_S = 0.15
SPEAKER = "speaker_0"


def _whisper(wav: Path, language: str | None) -> list[dict]:
    import mlx_whisper

    prompt = os.environ.get("VIDEO_USE_ASR_PROMPT", DEFAULT_PROMPT) or None
    r = mlx_whisper.transcribe(
        str(wav),
        path_or_hf_repo=os.environ.get("VIDEO_USE_ASR_MODEL", "mlx-community/whisper-large-v3-turbo"),
        language=language,
        word_timestamps=True,
        initial_prompt=prompt,
        condition_on_previous_text=prompt is None,
    )
    return [{"text": w["word"].strip(), "start": float(w["start"]), "end": float(w["end"])}
            for s in r["segments"] for w in s.get("words", []) if w["word"].strip()]


def _qwen3(wav: Path, language: str | None) -> list[dict]:
    from mlx_audio.stt.utils import load_model

    asr = load_model(os.environ["VIDEO_USE_ASR_MODEL"])
    aligner = load_model(os.environ["VIDEO_USE_ASR_ALIGNER"])
    lang = "Chinese" if (language or "zh").startswith("zh") else "English"
    text = asr.generate(str(wav), language=lang).text
    al = aligner.generate(str(wav), text=text, language=lang)
    return [{"text": s["text"], "start": float(s["start"]), "end": float(s["end"])}
            for s in al.segments if s["text"].strip()]


def _voiced_gaps(wav: Path, words: list[dict]) -> list[tuple[float, float]]:
    """Voiced spans not covered by any word, longer than GAP_MIN_S."""
    from silero_vad import get_speech_timestamps, load_silero_vad, read_audio

    speech = get_speech_timestamps(read_audio(str(wav)), load_silero_vad(), return_seconds=True)
    covered = sorted((w["start"], w["end"]) for w in words)
    gaps = []
    for seg in speech:
        cur = seg["start"]
        for a, b in covered:
            if b <= cur or a >= seg["end"]:
                continue
            if a - cur > GAP_MIN_S:
                gaps.append((cur, a))
            cur = max(cur, b)
        if seg["end"] - cur > GAP_MIN_S:
            gaps.append((cur, seg["end"]))
    return gaps


def transcribe_local(wav: Path, language: str | None = None) -> dict:
    engine = os.environ.get("VIDEO_USE_ASR_ENGINE", "whisper")
    words = (_qwen3 if engine == "qwen3" else _whisper)(wav, language or "zh")
    events = [{"text": "(filler?)", "start": a, "end": b, "type": "audio_event", "speaker_id": SPEAKER}
              for a, b in _voiced_gaps(wav, words)]
    items = [{**w, "type": "word", "speaker_id": SPEAKER} for w in words] + events
    items.sort(key=lambda w: w["start"])

    # Scribe interleaves `spacing` entries; pack_transcripts reads gap lengths from them.
    out, prev_end = [], None
    for w in items:
        if prev_end is not None and w["start"] > prev_end:
            out.append({"text": " ", "start": prev_end, "end": w["start"], "type": "spacing", "speaker_id": SPEAKER})
        out.append(w)
        prev_end = max(prev_end or 0.0, w["end"])
    return {
        "language_code": language or "zh",
        "text": "".join(w["text"] for w in words),
        "words": out,
        "local_asr": {"engine": engine, "model": os.environ.get("VIDEO_USE_ASR_MODEL"), "filler_gaps": len(events)},
    }
