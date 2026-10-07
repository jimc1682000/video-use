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
     them as cut candidates even when the ASR swallowed the word. Whisper only:
     Qwen3 keeps fillers itself, and its aligner's tight per-character spans make
     VAD gaps land mid-word (處 (filler?) 理), so tagging there is pure noise.
"""

from __future__ import annotations

import os
from pathlib import Path

DEFAULT_PROMPT = "嗯，那個，就是，呃，然後……對啊，喔。欸，我覺得，啊，就是說，嗯。"
GAP_MIN_S = 0.15
SR = 16000
CHUNK_S = 60.0  # qwen3 window; ~4 GB peak at this size
CHUNK_PAD_S = 0.2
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


def _chunks(speech: list[dict], total_s: float) -> list[tuple[float, float]]:
    """Group VAD speech into windows of at most CHUNK_S, cutting only in silence
    (or hard-splitting a single speech run longer than CHUNK_S)."""
    out, cur = [], None
    for seg in speech:
        a, b = seg["start"], seg["end"]
        if cur and b - cur[0] <= CHUNK_S:
            cur[1] = b
            continue
        if cur:
            out.append(tuple(cur))
        while b - a > CHUNK_S:
            out.append((a, a + CHUNK_S))
            a += CHUNK_S
        cur = [a, b]
    if cur:
        out.append(tuple(cur))
    return [(max(0.0, a - CHUNK_PAD_S), min(total_s, b + CHUNK_PAD_S)) for a, b in out]


def _qwen3(audio, speech: list[dict], language: str | None) -> list[dict]:
    """Qwen3-ASR + forced aligner on <=CHUNK_S windows: a whole long file in one
    generate() call exhausts memory within seconds."""
    import mlx.core as mx
    from mlx_audio.stt.utils import load_model

    asr = load_model(os.environ["VIDEO_USE_ASR_MODEL"])
    aligner = load_model(os.environ["VIDEO_USE_ASR_ALIGNER"])
    zh = (language or "zh").startswith("zh")
    lang = "Chinese" if zh else "English"
    to_tw = None
    if zh:
        import opencc
        to_tw = opencc.OpenCC("s2tw").convert  # Qwen3 emits simplified; char-level only (s2twp rewrites vocabulary), align on the converted text
    words = []
    for a, b in _chunks(speech, len(audio) / SR):
        clip = audio[int(a * SR):int(b * SR)]
        text = asr.generate(clip, language=lang).text
        if to_tw:
            text = to_tw(text)
        if text.strip():
            al = aligner.generate(clip, text=text, language=lang)
            words += [{"text": t["text"], "start": a + float(t["start"]), "end": a + float(t["end"])}
                      for t in al.segments if t["text"].strip()]
        mx.clear_cache()
    return words


def _read_audio(wav: Path):
    """transcribe.py extracts 16 kHz mono s16le; silero's read_audio would need torchaudio."""
    import wave

    import numpy as np

    with wave.open(str(wav)) as f:
        pcm = np.frombuffer(f.readframes(f.getnframes()), dtype=np.int16)
    return pcm.astype(np.float32) / 32768.0


def _speech(audio) -> list[dict]:
    import torch
    from silero_vad import get_speech_timestamps, load_silero_vad

    return get_speech_timestamps(torch.from_numpy(audio), load_silero_vad(), return_seconds=True)


def _voiced_gaps(speech: list[dict], words: list[dict]) -> list[tuple[float, float]]:
    """Voiced spans not covered by any word, longer than GAP_MIN_S."""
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
    audio = _read_audio(wav)
    speech = _speech(audio)
    if engine == "qwen3":
        words = _qwen3(audio, speech, language or "zh")
    else:
        words = _whisper(wav, language or "zh")
    gaps = [] if engine == "qwen3" else _voiced_gaps(speech, words)
    events = [{"text": "(filler?)", "start": a, "end": b, "type": "audio_event", "speaker_id": SPEAKER}
              for a, b in gaps]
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
