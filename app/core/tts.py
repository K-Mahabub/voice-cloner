"""Base text-to-speech (English / Bangla). Output is later converted to the user's voice by RVC.

Engines:
  * "mms"  – Meta MMS-TTS (VITS) via transformers. Offline after first download.
  * "edge" – Microsoft Edge neural voices via edge-tts. Better quality, needs internet.
"""
from __future__ import annotations

import asyncio
import re
from pathlib import Path

import numpy as np
import soundfile as sf

LANGUAGES = {"English": "eng", "Bangla": "ben"}

MMS_MODELS = {"eng": "facebook/mms-tts-eng", "ben": "facebook/mms-tts-ben"}

EDGE_VOICES = {
    "eng": ["en-US-GuyNeural", "en-US-JennyNeural", "en-GB-RyanNeural", "en-GB-SoniaNeural",
            "en-IN-PrabhatNeural", "en-IN-NeerjaNeural"],
    "ben": ["bn-BD-PradeepNeural", "bn-BD-NabanitaNeural", "bn-IN-BashkarNeural",
            "bn-IN-TanishaaNeural"],
}

_mms_cache: dict[str, tuple] = {}


def split_sentences(text: str, max_chars: int = 220) -> list[str]:
    """Split on sentence enders (incl. Bangla daari '।'), then hard-wrap long pieces."""
    text = re.sub(r"[ \t]+", " ", text.strip())
    parts = [p.strip() for p in re.split(r"(?<=[.!?।\n])\s*", text) if p.strip()]
    out = []
    for p in parts:
        while len(p) > max_chars:
            cut = p.rfind(" ", 0, max_chars)
            cut = cut if cut > 40 else max_chars
            out.append(p[:cut].strip())
            p = p[cut:].strip()
        if p:
            out.append(p)
    return out


def _load_mms(lang: str):
    if lang not in _mms_cache:
        import torch
        from transformers import AutoTokenizer, VitsModel

        torch.set_num_threads(max(1, torch.get_num_threads()))
        repo = MMS_MODELS[lang]
        tok = AutoTokenizer.from_pretrained(repo)
        model = VitsModel.from_pretrained(repo).eval()
        _mms_cache[lang] = (tok, model)
    return _mms_cache[lang]


def _romanize(text: str) -> str:
    try:
        import uroman as ur

        return ur.Uroman().romanize_string(text)
    except Exception as e:  # pragma: no cover
        raise RuntimeError("This MMS voice needs the 'uroman' package: pip install uroman") from e


def synth_mms(text: str, lang: str, out_wav: Path, speed: float = 1.0) -> Path:
    import torch

    tok, model = _load_mms(lang)
    model.speaking_rate = float(speed)
    sr = model.config.sampling_rate
    pieces = []
    gap = np.zeros(int(sr * 0.25), dtype=np.float32)
    for sent in split_sentences(text):
        s = _romanize(sent) if getattr(tok, "is_uroman", False) else sent
        inputs = tok(s, return_tensors="pt")
        if inputs["input_ids"].shape[-1] == 0:
            continue
        torch.manual_seed(0)  # stable output for the same text
        with torch.no_grad():
            wav = model(**inputs).waveform[0].cpu().numpy().astype(np.float32)
        pieces += [wav, gap]
    if not pieces:
        raise ValueError("Nothing to speak — the text has no pronounceable characters.")
    audio = np.concatenate(pieces)
    audio = audio / max(1e-6, float(np.abs(audio).max())) * 0.9
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_wav), audio, sr, subtype="PCM_16")
    return out_wav


def synth_edge(text: str, voice: str, out_wav: Path, speed: float = 1.0) -> Path:
    import edge_tts

    from app.core.audio_io import to_wav

    rate = f"{int(round((speed - 1.0) * 100)):+d}%"
    mp3 = out_wav.with_suffix(".edge.mp3")
    out_wav.parent.mkdir(parents=True, exist_ok=True)

    async def _run():
        await edge_tts.Communicate(text, voice, rate=rate).save(str(mp3))

    try:
        asyncio.run(_run())
    except Exception as e:
        raise RuntimeError(f"Online TTS failed (internet connection?): {e}") from e
    to_wav(mp3, out_wav, sample_rate=24000)
    mp3.unlink(missing_ok=True)
    return out_wav


def synthesize(text: str, language: str, engine: str, out_wav: Path,
               speed: float = 1.0, edge_voice: str | None = None) -> Path:
    lang = LANGUAGES.get(language, language)
    if not text.strip():
        raise ValueError("Please type some text first.")
    if engine == "edge":
        return synth_edge(text, edge_voice or EDGE_VOICES[lang][0], out_wav, speed)
    return synth_mms(text, lang, out_wav, speed)
