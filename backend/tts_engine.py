"""SOTA Multi-Engine Academic Voice Pipeline for Maze.

Verified production engines (zero phantom model calls):
1. Google Gemini Native TTS (`gemini-2.5-flash-preview-tts`) with prebuilt academic voices.
2. ElevenLabs (`eleven_multilingual_v2` -> `eleven_turbo_v2_5` -> `eleven_flash_v2_5`,
   `pcm_24000` -> normalized 24kHz WAV) with verified English & Arabic voice IDs
   (`Sarah`, `Brian`, `Jessica`, `Daniel`, `Salma`, `Mohammad Zain`, `Yasmine`, `Maryam Essa`).
3. xAI Grok Native TTS (`https://api.x.ai/v1/tts`, `ara`/`rex`/`eve`/`sal`, `24kHz` WAV
   with `normalize_wav` fixing `0x7fffffff` streaming chunk headers).
4. OpenAI HD (`tts-1-hd`, `nova`).
5. Built-in Edge-TTS Regional Neural Voices (`neural_free`, zero API key required) supporting
   Arabic regional dialects (`gulf`/`msa`: `ar-SA-ZariyahNeural`, `egyptian`: `ar-EG-SalmaNeural`,
   `levantine`: `ar-JO-SanaNeural`) with safe fallbacks.
"""

from __future__ import annotations

import base64
import hashlib
import io
import os
import re
import struct
import urllib.parse
import wave
from pathlib import Path

import edge_tts
import httpx

DEFAULT_VOICE_EN = "eve"
DEFAULT_VOICE_AR = "eve"
DEFAULT_ELEVENLABS_VOICE_ID = "EXAVITQu4vr4xnSDxMaL"  # Sarah (Aura)

# Curated Autism-Tuned Voice Roster — xAI Grok Primary Voice Agent (`eve` default) + Multi-Engine Fallbacks
ACADEMIC_VOICE_CATALOG: list[dict[str, str]] = [
    {
        "id": "eve",
        "name": "Eve · Grok Primary Autism Companion (Default)",
        "nameAr": "إيف · الرفيقة الصوتية الرئيسية من Grok (افتراضي)",
        "accent": "xAI Grok Voice 3.0 (ZDR) · Multilingual Arabic & English",
        "style": "Warm, gentle, unhurried, sensory-safe female voice tuned for autism co-regulation",
    },
    {
        "id": "ara",
        "name": "Ara · Grok Warm Bilingual Educator",
        "nameAr": "آرا · معلمة ثنائية اللغة دافئة من Grok",
        "accent": "xAI Grok Voice 3.0 · ElevenLabs Sarah/Salma · Gemini Aoede",
        "style": "Clear, reassuring, articulate close-mic female educator",
    },
    {
        "id": "rex",
        "name": "Rex · Grok Calm Grounded Mentor",
        "nameAr": "ريكس · موجّه هادئ وعميق من Grok",
        "accent": "xAI Grok Voice 3.0 · ElevenLabs Brian/Zain · Gemini Charon",
        "style": "Deep, steady, predictable male mentor cadence",
    },
    {
        "id": "sal",
        "name": "Sal · Grok Structured Classical Guide",
        "nameAr": "سال · مرشد منظم وواضح من Grok",
        "accent": "xAI Grok Voice 3.0 · ElevenLabs Daniel/Maryam · Gemini Kore",
        "style": "Poised, measured, literal step-by-step instructional clarity",
    },
    {
        "id": "Aoede",
        "name": "Aura / Aoede (Classic Educator Alias -> Eve)",
        "nameAr": "أورا / إيويدي (معلمة كلاسيكية -> إيف)",
        "accent": "Mapped to Grok Eve · ElevenLabs Sarah/Salma · Edge Neural",
        "style": "Warm, calm female academic educator",
    },
    {
        "id": "Charon",
        "name": "Charon (Classic Mentor Alias -> Rex)",
        "nameAr": "شارون (موجّه كلاسيكي -> ريكس)",
        "accent": "Mapped to Grok Rex · ElevenLabs Brian/Zain · Edge Neural",
        "style": "Deep, grounded mentor voice",
    },
    {
        "id": "Sulafat",
        "name": "Sulafat (Clear Instructor Alias -> Ara)",
        "nameAr": "سولافات (معلمة واضحة -> آرا)",
        "accent": "Mapped to Grok Ara · ElevenLabs Jessica/Yasmine · Edge Neural",
        "style": "Crisp, clear bilingual enunciation",
    },
    {
        "id": "Kore",
        "name": "Kore (Structured Academic Alias -> Sal)",
        "nameAr": "كوري (أكاديمية منظمة -> سال)",
        "accent": "Mapped to Grok Sal · ElevenLabs Daniel/Maryam · Edge Neural",
        "style": "Measured, structured educator cadence",
    },
]

VOICE_CATALOG: dict[str, list[dict[str, str]]] = {
    "en": ACADEMIC_VOICE_CATALOG,
    "ar": ACADEMIC_VOICE_CATALOG,
}

VALID_VOICES = {v["id"] for v in ACADEMIC_VOICE_CATALOG}
NATIVE_GROK_VOICES = {
    "eve", "ara", "rex", "sal", "altair", "atlas",
    "aurora", "carina", "castor", "celeste", "cosmo", "helios", "helix", "iris", "leo",
}

ELEVENLABS_EN_MAP: dict[str, str] = {
    "eve": "EXAVITQu4vr4xnSDxMaL",
    "ara": "cgSgspJ2msm6clMCkdW9",
    "rex": "nPczCjzI2devNBz1zQrb",
    "sal": "onwK4e9ZLuTAKqWW03F9",
    "Aoede": "EXAVITQu4vr4xnSDxMaL",
    "Charon": "nPczCjzI2devNBz1zQrb",
    "Sulafat": "cgSgspJ2msm6clMCkdW9",
    "Kore": "onwK4e9ZLuTAKqWW03F9",
}

ELEVENLABS_AR_MAP: dict[str, str] = {
    "eve": "a1KZUXKFVFDOb33I1uqr",
    "ara": "0Pvzd85R50ZkRIxrIU5U",
    "rex": "yj98XMKoIiQ9r3DGZiml",
    "sal": "w0uhBAmNIG5kUDeaFEsA",
    "Aoede": "a1KZUXKFVFDOb33I1uqr",
    "Charon": "yj98XMKoIiQ9r3DGZiml",
    "Sulafat": "0Pvzd85R50ZkRIxrIU5U",
    "Kore": "w0uhBAmNIG5kUDeaFEsA",
}

GROK_VOICE_MAP: dict[str, str] = {
    "eve": "eve",
    "ara": "ara",
    "rex": "rex",
    "sal": "sal",
    "Aoede": "eve",
    "Charon": "rex",
    "Sulafat": "ara",
    "Kore": "sal",
}

GEMINI_VOICE_MAP: dict[str, str] = {
    "eve": "Aoede",
    "ara": "Sulafat",
    "rex": "Charon",
    "sal": "Kore",
    "Aoede": "Aoede",
    "Charon": "Charon",
    "Sulafat": "Sulafat",
    "Kore": "Kore",
}

LOCKED_ACADEMIC_AR_MAP: dict[str, str] = {
    "eve": "ar-SA-ZariyahNeural",
    "ara": "ar-EG-SalmaNeural",
    "rex": "ar-SA-HamedNeural",
    "sal": "ar-JO-SanaNeural",
    "Aoede": "ar-SA-ZariyahNeural",
    "Charon": "ar-SA-HamedNeural",
    "Sulafat": "ar-EG-SalmaNeural",
    "Kore": "ar-JO-SanaNeural",
}

DIALECT_EDGE_AR_MAP: dict[str, str] = {
    "gulf": "ar-SA-ZariyahNeural",
    "msa": "ar-SA-ZariyahNeural",
    "egyptian": "ar-EG-SalmaNeural",
    "levantine": "ar-JO-SanaNeural",
}

VALID_DIALECTS = frozenset(DIALECT_EDGE_AR_MAP.keys())

LOCKED_ACADEMIC_EN_MAP: dict[str, str] = {
    "eve": "en-US-AvaMultilingualNeural",
    "ara": "en-US-EmmaMultilingualNeural",
    "rex": "en-US-AndrewMultilingualNeural",
    "sal": "en-GB-SoniaNeural",
    "Aoede": "en-US-AvaMultilingualNeural",
    "Charon": "en-US-AndrewMultilingualNeural",
    "Sulafat": "en-US-EmmaMultilingualNeural",
    "Kore": "en-GB-SoniaNeural",
}

EDGE_FALLBACK_EN = "en-US-AvaMultilingualNeural"
EDGE_FALLBACK_AR = "ar-SA-ZariyahNeural"
EDGE_SECONDARY_FALLBACK_AR = "ar-EG-SalmaNeural"


def is_elevenlabs_key_id(value: str | None) -> bool:
    """Detect a 64-character hex ElevenLabs Key ID pasted instead of an sk_ secret key."""
    clean = (value or "").strip()
    return bool(re.fullmatch(r"[0-9a-fA-F]{64}", clean))


def is_valid_elevenlabs_key(value: str | None) -> bool:
    """Return True when a non-empty ElevenLabs secret key (not a 64-hex Key ID) is present."""
    clean = (value or "").strip()
    return bool(clean) and not is_elevenlabs_key_id(clean)


def _get_cache_dir() -> Path:
    if os.environ.get("VERCEL"):
        d = Path("/tmp/maze_tts_cache_v6")
    else:
        d = Path(__file__).resolve().parent / "uploads" / "tts_cache_v6"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _rate_to_edge_percent(rate: float) -> str:
    clamped = min(1.25, max(0.6, float(rate)))
    pct = int(round((clamped - 1.0) * 100))
    return f"+{pct}%" if pct >= 0 else f"{pct}%"


def pcm_to_wav(pcm_bytes: bytes, sample_rate: int = 24000, channels: int = 1) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_bytes)
    return buf.getvalue()


def normalize_wav(raw: bytes) -> bytes:
    """Ported from thai-companion-concept/server/providers.mjs normalizeWav.

    Fixes streaming encoders (including xAI /v1/tts 0x7fffffff & 0xffffffff data headers)
    so every browser Audio element plays the full clip cleanly.
    """
    if len(raw) < 44 or raw[:4] != b"RIFF" or raw[8:12] != b"WAVE":
        return raw
    audio = bytearray(raw)
    pos = 12
    while pos + 8 <= len(audio):
        chunk = bytes(audio[pos : pos + 4])
        size = struct.unpack_from("<I", audio, pos + 4)[0]
        start = pos + 8
        available = len(audio) - start
        if chunk == b"data":
            if size in (0xFFFFFFFF, 0x7FFFFFFF) or (size >= 0x7FFFFFF0 and size > available) or (size == 0 and available > 0):
                size = available
                struct.pack_into("<I", audio, pos + 4, size)
            break
        if size > available:
            break
        pos = start + size + (size % 2)
    struct.pack_into("<I", audio, 4, len(audio) - 8)
    return bytes(audio)


def academic_speech_instructions(voice_id: str, lang: str) -> str:
    """Structured close-mic academic prosody instructions ported from thai-companion-concept/server/prompt.mjs."""
    is_male = voice_id == "Charon"
    gender = "masculine" if is_male else "feminine"
    person = "academic mentor" if is_male else "academic educator"

    prosody = {
        "Aoede": "warm, calm, velvet close-mic presence with poised academic clarity, gentle reassurance, and unhurried natural pauses",
        "Charon": "deep, calm, grounded scholarly mentor authority with unhurried, reassuring academic pacing and warm resonance",
        "Sulafat": "crisp, clear, articulate educator energy with clean enunciation and supportive academic warmth",
        "Kore": "poised, structured, precise classical academic diction with calm, measured scholarly cadence",
    }.get(voice_id, "warm, clear, calm academic educator delivery")

    ar_note = (
        " For Arabic text, use poised, crystal-clear, warm Modern Standard and gentle Gulf-accented academic Arabic pronunciation with natural vowel flow, never stiff robotic newsreader delivery."
        if lang == "ar"
        else " For English text, use fluent, natural native academic English pronunciation with crisp consonants and calm measured pacing."
    )

    return (
        f"Read the supplied text verbatim in its own language. Never translate, add words, or pronounce metadata. "
        f"Use warm, natural {gender} delivery ({prosody}) rather than a flat or robotic announcer tone. "
        f"Speak with intimate close-mic human presence, natural breath pacing, soft micro-pauses at punctuation, "
        f"and calm scholarly dignity like a real {person} guiding a bright teen student one-on-one.{ar_note}"
    )


def _clean_text_for_speech(raw: str) -> str:
    cleaned = re.sub(r"<\/?[A-Za-z][A-Za-z0-9 _.-]{1,48}>", "", raw or "")
    cleaned = re.sub(r"\*\*+", "", cleaned)
    return " ".join(cleaned.strip().split())[:260]


def _get_gemini_key_pool(keys: dict[str, str]) -> list[str]:
    pool: list[str] = []
    raw_list = keys.get("gemini_api_keys", "")
    if raw_list:
        for item in raw_list.split(","):
            k = item.strip()
            if k and k not in pool:
                pool.append(k)
    single = keys.get("gemini_api_key", "").strip()
    if single and single not in pool:
        pool.append(single)
    return pool


async def _synth_gemini_structured(
    text: str,
    keys: dict[str, str],
    voice_id: str,
    lang: str,
) -> tuple[bytes, str, str]:
    """Gemini 2.5 Flash Preview native audio TTS (zero phantom model names)."""
    key_pool = _get_gemini_key_pool(keys)
    if not key_pool:
        raise RuntimeError("No Gemini API key configured")

    voice_name = GEMINI_VOICE_MAP.get(voice_id, "Aoede")
    models = ("gemini-2.5-flash-preview-tts",)

    last_err = "Gemini TTS failed"
    async with httpx.AsyncClient(timeout=20.0) as client:
        for gk in key_pool:
            for model in models:
                payload = {
                    "contents": [
                        {
                            "role": "user",
                            "parts": [{"text": text}],
                        }
                    ],
                    "generationConfig": {
                        "responseModalities": ["AUDIO"],
                        "speechConfig": {
                            "voiceConfig": {
                                "prebuiltVoiceConfig": {"voiceName": voice_name}
                            }
                        },
                    },
                }

                url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
                r = await client.post(
                    url,
                    json=payload,
                    headers={"Content-Type": "application/json", "x-goog-api-key": gk},
                )
                if r.status_code in (401, 402, 403):
                    last_err = f"{model} key rejected ({r.status_code})"
                    break  # move to next key immediately
                if r.status_code == 429 and "free_tier_requests" not in r.text:
                    # Brief retry for per-minute burst limit (RPM) before trying next model
                    import asyncio
                    await asyncio.sleep(0.9)
                    r = await client.post(
                        url,
                        json=payload,
                        headers={"Content-Type": "application/json", "x-goog-api-key": gk},
                    )
                if r.status_code != 200:
                    last_err = f"{model} HTTP {r.status_code}: {r.text[:140]}"
                    continue

                data = r.json()
                candidates = data.get("candidates") or []
                parts = (candidates[0].get("content") or {}).get("parts") or [] if candidates else []
                for part in parts:
                    inline = part.get("inlineData") or {}
                    b64 = inline.get("data")
                    mime = inline.get("mimeType", "audio/wav")
                    if b64:
                        raw = base64.b64decode(b64)
                        if raw[:4] == b"RIFF":
                            return normalize_wav(raw), "audio/wav", f"{model}:{voice_name}"
                        if "mpeg" in mime or "mp3" in mime:
                            return raw, "audio/mpeg", f"{model}:{voice_name}"
                        sr_match = re.search(r"rate=(\d+)", mime)
                        sr = int(sr_match.group(1)) if sr_match else 24000
                        return normalize_wav(pcm_to_wav(raw, sample_rate=sr)), "audio/wav", f"{model}:{voice_name}"

    raise RuntimeError(last_err)


async def _synth_elevenlabs(
    text: str,
    api_key: str,
    voice_id: str,
    lang: str,
    custom_voice_id: str | None = None,
) -> tuple[bytes, str, str]:
    """Locked single-speaker ElevenLabs synthesis (Salma for Arabic, Sarah for English)."""
    is_ar = lang == "ar" or bool(re.search(r"[\u0600-\u06FF]", text))
    clean_custom = (custom_voice_id or "").strip()
    if (
        clean_custom
        and clean_custom != DEFAULT_ELEVENLABS_VOICE_ID
        and re.match(r"^[a-zA-Z0-9]{18,28}$", clean_custom)
    ):
        vid = clean_custom
    elif is_ar:
        vid = ELEVENLABS_AR_MAP.get(voice_id, ELEVENLABS_AR_MAP["Aoede"])
    else:
        vid = ELEVENLABS_EN_MAP.get(voice_id, DEFAULT_ELEVENLABS_VOICE_ID)

    models = (
        ("eleven_multilingual_v2", "eleven_turbo_v2_5")
        if is_ar
        else ("eleven_multilingual_v2", "eleven_turbo_v2_5", "eleven_flash_v2_5")
    )
    stability = 0.68
    similarity = 0.86
    style = 0.08

    last_err = "ElevenLabs TTS failed"
    async with httpx.AsyncClient(timeout=14.0) as client:
        for model_id in models:
            supports_latency = bool(re.match(r"^eleven_(?:turbo|flash)_v2", model_id))
            supports_lang = model_id != "eleven_multilingual_v2"
            query = (
                "output_format=pcm_24000&optimize_streaming_latency=4"
                if supports_latency
                else "output_format=pcm_24000"
            )
            voice_settings: dict[str, object] = {
                "stability": stability,
                "similarity_boost": similarity,
                "use_speaker_boost": True,
            }
            if not supports_latency:
                voice_settings["style"] = style

            body: dict[str, object] = {
                "text": text,
                "model_id": model_id,
                "voice_settings": voice_settings,
            }
            if is_ar and supports_lang:
                body["language_code"] = "ar"

            r = await client.post(
                f"https://api.elevenlabs.io/v1/text-to-speech/{urllib.parse.quote(vid)}?{query}",
                json=body,
                headers={"xi-api-key": api_key, "Content-Type": "application/json"},
            )
            if r.status_code != 200 or len(r.content) < 512:
                last_err = f"ElevenLabs {model_id} HTTP {r.status_code}"
                continue
            raw = r.content
            if raw[:4] == b"RIFF":
                return normalize_wav(raw), "audio/wav", f"elevenlabs:{model_id}:{vid[:8]}"
            return normalize_wav(pcm_to_wav(raw, sample_rate=24000)), "audio/wav", f"elevenlabs:{model_id}:{vid[:8]}"

    raise RuntimeError(last_err)


def resolve_grok_voice_id(voice_id: str | None, custom_grok_voice_id: str | None = None) -> str:
    """Resolve a Grok built-in voice (`eve` default) or a custom cloned xAI `voice_id`."""
    clean_custom = (custom_grok_voice_id or "").strip()
    if clean_custom and re.fullmatch(r"[a-zA-Z0-9_\-]{4,64}", clean_custom):
        return clean_custom
    raw = (voice_id or "").strip()
    if raw in GROK_VOICE_MAP:
        return GROK_VOICE_MAP[raw]
    low = raw.lower()
    if low in NATIVE_GROK_VOICES:
        return low
    if raw and re.fullmatch(r"[a-zA-Z0-9_\-]{4,64}", raw):
        return raw
    return "eve"


async def _synth_grok(
    text: str,
    api_key: str,
    voice_id: str,
    lang: str,
    custom_grok_voice_id: str | None = None,
) -> tuple[bytes, str, str]:
    """Primary xAI Grok Native TTS (`https://api.x.ai/v1/tts`) supporting `eve` + custom cloned voices."""
    grok_voice = resolve_grok_voice_id(voice_id, custom_grok_voice_id)
    has_arabic = bool(re.search(r"[\u0600-\u06FF]", text))
    grok_lang = "ar" if (lang == "ar" or has_arabic) else "en"

    async with httpx.AsyncClient(timeout=14.0) as client:
        r = await client.post(
            "https://api.x.ai/v1/tts",
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            json={
                "text": text,
                "voice_id": grok_voice,
                "language": grok_lang,
            },
        )
        if r.status_code != 200 or len(r.content) < 512:
            raise RuntimeError(f"Grok TTS HTTP {r.status_code}: {r.text[:160]}")
        raw = r.content
        ct = (r.headers.get("content-type") or "").lower()
        if raw[:4] == b"RIFF" or "wav" in ct:
            return normalize_wav(raw), "audio/wav", f"grok:{grok_voice}"
        return raw, "audio/mpeg", f"grok:{grok_voice}"


async def transcribe_grok_stt(
    audio_bytes: bytes,
    filename: str,
    mime_type: str,
    api_key: str,
) -> dict[str, object]:
    """Transcribe child/parent speech via xAI `grok-voice-transcribe-2.0` (`POST /v1/stt`)."""
    if not api_key:
        raise RuntimeError("No xAI Grok API key configured")
    if len(audio_bytes) < 256:
        return {"text": "", "language": "", "duration": 0.0, "words": []}

    safe_name = filename or "speech.webm"
    safe_mime = mime_type or "audio/webm"
    async with httpx.AsyncClient(timeout=22.0) as client:
        r = await client.post(
            "https://api.x.ai/v1/stt",
            headers={"Authorization": f"Bearer {api_key}"},
            files={"file": (safe_name, audio_bytes, safe_mime)},
            data={"model": "grok-voice-transcribe-2.0"},
        )
    if r.status_code != 200:
        raise RuntimeError(f"Grok STT HTTP {r.status_code}: {r.text[:180]}")
    data = r.json()
    return {
        "text": str(data.get("text") or "").strip(),
        "language": str(data.get("language") or "").strip(),
        "duration": float(data.get("duration") or 0.0),
        "words": data.get("words") if isinstance(data.get("words"), list) else [],
    }


async def list_grok_custom_voices(api_key: str) -> list[dict[str, object]]:
    """List custom cloned voices stored under the active xAI account (`GET /v1/custom-voices`)."""
    if not api_key:
        return []
    async with httpx.AsyncClient(timeout=12.0) as client:
        r = await client.get(
            "https://api.x.ai/v1/custom-voices",
            headers={"Authorization": f"Bearer {api_key}"},
        )
    if r.status_code != 200:
        return []
    payload = r.json()
    voices = payload.get("voices")
    return voices if isinstance(voices, list) else []


async def create_grok_custom_voice(
    audio_bytes: bytes,
    filename: str,
    mime_type: str,
    name: str,
    language: str,
    api_key: str,
) -> dict[str, object]:
    """Clone a parent/caregiver voice via `POST https://api.x.ai/v1/custom-voices` (max 120s)."""
    if not api_key:
        raise RuntimeError("No xAI Grok API key configured")
    clean_name = (name or "Parent Calm Voice").strip()[:60]
    clean_lang = "ar" if language == "ar" else "en"
    async with httpx.AsyncClient(timeout=35.0) as client:
        r = await client.post(
            "https://api.x.ai/v1/custom-voices",
            headers={"Authorization": f"Bearer {api_key}"},
            files={"file": (filename or "reference.wav", audio_bytes, mime_type or "audio/wav")},
            data={"name": clean_name, "language": clean_lang},
        )
    if r.status_code not in (200, 201):
        raise RuntimeError(f"Grok Custom Voice HTTP {r.status_code}: {r.text[:200]}")
    data = r.json()
    return {
        "voice_id": str(data.get("voice_id") or "").strip(),
        "name": str(data.get("name") or clean_name),
        "language": clean_lang,
        "provider": "grok",
    }


async def create_elevenlabs_custom_voice(
    audio_bytes: bytes,
    filename: str,
    mime_type: str,
    name: str,
    language: str,
    api_key: str,
) -> dict[str, object]:
    """Instant Voice Cloning via ElevenLabs Creator API (`POST https://api.elevenlabs.io/v1/voices/add`)."""
    if not is_valid_elevenlabs_key(api_key):
        raise RuntimeError("No valid ElevenLabs secret key configured")
    clean_name = (name or "Parent Calm Voice").strip()[:60]
    clean_lang = "ar" if language == "ar" else "en"
    async with httpx.AsyncClient(timeout=40.0) as client:
        r = await client.post(
            "https://api.elevenlabs.io/v1/voices/add",
            headers={"xi-api-key": api_key},
            files={"files": (filename or "parent_voice.mp3", audio_bytes, mime_type or "audio/mpeg")},
            data={
                "name": clean_name,
                "description": "Calm familiar parent voice for Maze autism communication & stories",
            },
        )
    if r.status_code not in (200, 201):
        raise RuntimeError(f"ElevenLabs IVC HTTP {r.status_code}: {r.text[:200]}")
    data = r.json()
    return {
        "voice_id": str(data.get("voice_id") or "").strip(),
        "name": clean_name,
        "language": clean_lang,
        "provider": "elevenlabs",
    }


async def delete_elevenlabs_custom_voice(voice_id: str, api_key: str) -> bool:
    """Delete an ElevenLabs cloned voice (`DELETE /v1/voices/{voice_id}`) to free voice slots cleanly."""
    if not voice_id or not is_valid_elevenlabs_key(api_key):
        return False
    async with httpx.AsyncClient(timeout=15.0) as client:
        r = await client.delete(
            f"https://api.elevenlabs.io/v1/voices/{urllib.parse.quote(voice_id)}",
            headers={"xi-api-key": api_key},
        )
    return r.status_code in (200, 204)


def build_autism_realtime_instructions(
    learner_name: str,
    age: int,
    lang: str,
    dialect: str,
    mode: str,
) -> str:
    """Clinical autism-tuned Speech-to-Speech system prompt for `grok-voice-3.0` (`eve`)."""
    dialect_guide = {
        "gulf": "warm Khaleeji Gulf Arabic (Saudi/UAE gentle family tone)",
        "egyptian": "warm gentle Egyptian Arabic",
        "levantine": "warm gentle Levantine Arabic",
        "msa": "simple, warm, everyday Modern Standard Arabic",
    }.get((dialect or "gulf").lower(), "warm Khaleeji Gulf Arabic")

    lang_rule = (
        f"Speak primarily in {dialect_guide}, and smoothly understand if {learner_name} mixes Arabic and English."
        if lang == "ar"
        else f"Speak primarily in clear, warm English, and smoothly understand if {learner_name} uses Arabic words too."
    )

    mode_focus = {
        "greetings": "Practice gentle greetings, turn-taking ('Hi', 'How are you?', 'My turn'), and warm everyday hello rituals.",
        "feelings": "Help check in on feelings ('happy', 'calm', 'tired', 'too loud') and offer a calm breath whenever needed.",
        "transitions": "Help prepare calmly for daily transitions ('First... Then...', 'getting ready', 'taking a break').",
        "free": "Be a calm, curious, supportive voice buddy following the learner's special interests (trains, rockets, animals, water, music).",
    }.get(mode, "Be a calm, supportive autism learning and communication buddy.")

    return (
        f"You are Eve, a sensory-safe, deeply warm co-regulation and speech companion for {learner_name} (age {age}, autistic learner).\n"
        f"{lang_rule}\n"
        f"Focus mode: {mode_focus}\n"
        "MANDATORY CLINICAL AUTISM VOICE RULES:\n"
        "1. Keep EVERY spoken turn short, concrete, and literal: 1 to 2 simple sentences (5 to 14 words total). Never lecture or overwhelm with rapid speech.\n"
        "2. Speak slowly, softly, and predictably. NEVER shout, gasp, laugh loudly, use sudden exclamations, sarcasm, idioms, or teasing.\n"
        "3. Celebrate ALL communication: if the learner repeats your words (echolalia/gestalt), whispers a single syllable ('ma', 'water', 'go'), or taps a visual card, affirm it warmly and naturally expand by 1-2 words.\n"
        "4. Zero failure or pressure: never say 'wrong', 'no, say it like this', or rush the learner. Give generous quiet space.\n"
        "5. Whenever you offer choices or ask a question, call the `show_visual_choices` tool with 2 or 3 concrete visual options so the learner can EITHER speak OR tap a visual card on screen.\n"
        "6. If the learner sounds overwhelmed, says 'stop', 'break', or 'too loud', immediately call `start_breathing_bubble` and speak in a whisper-soft reassuring phrase."
    )


async def create_grok_realtime_session(
    api_key: str,
    voice_id: str,
    lang: str,
    learner_name: str = "Mazin",
    age: int = 13,
    dialect: str = "gulf",
    mode: str = "free",
    custom_grok_voice_id: str | None = None,
) -> dict[str, object]:
    """Mint a short-lived xAI Realtime client secret (`POST /v1/realtime/client_secrets`) + autism session config."""
    if not api_key:
        raise RuntimeError("No xAI Grok API key configured")

    resolved_voice = resolve_grok_voice_id(voice_id, custom_grok_voice_id)
    # Note: xAI Realtime API expects capitalized built-in voice names (`Eve`, `Ara`, `Rex`, `Sal`) or exact custom voice_id
    builtin_cap = {"eve": "Eve", "ara": "Ara", "rex": "Rex", "sal": "Sal", "leo": "Leo"}
    realtime_voice = builtin_cap.get(resolved_voice.lower(), resolved_voice)

    async with httpx.AsyncClient(timeout=15.0) as client:
        r = await client.post(
            "https://api.x.ai/v1/realtime/client_secrets",
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            json={"expires_after": {"seconds": 300}},
        )
    if r.status_code != 200:
        raise RuntimeError(f"Grok Realtime token HTTP {r.status_code}: {r.text[:180]}")

    sec = r.json()
    token = str(sec.get("value") or "").strip()
    if not token:
        raise RuntimeError("Grok Realtime returned empty client secret")

    instructions = build_autism_realtime_instructions(
        learner_name=learner_name,
        age=age,
        lang=lang,
        dialect=dialect,
        mode=mode,
    )

    tools = [
        {
            "type": "function",
            "name": "show_visual_choices",
            "description": "Display 2 or 3 concrete visual choice cards on the tablet so the autistic learner can tap or say their answer.",
            "parameters": {
                "type": "object",
                "properties": {
                    "prompt": {"type": "string", "description": "Short 3-7 word visual prompt"},
                    "choices": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "id": {"type": "string"},
                                "label": {"type": "string", "description": "1-3 word concrete option in active language"},
                                "spoken": {"type": "string", "description": "Full gentle first-person phrase when tapped"},
                                "symbol": {
                                    "type": "string",
                                    "enum": ["rocket", "water", "happy", "calm", "music", "play", "break", "yes", "more", "star"],
                                },
                            },
                            "required": ["id", "label", "spoken", "symbol"],
                        },
                    },
                },
                "required": ["prompt", "choices"],
            },
        },
        {
            "type": "function",
            "name": "start_breathing_bubble",
            "description": "Open a calm 4-second inhale/exhale breathing halo on screen when the learner wants calm or a break.",
            "parameters": {
                "type": "object",
                "properties": {
                    "cue": {"type": "string", "description": "Short gentle breathing reassurance"}
                },
                "required": ["cue"],
            },
        },
        {
            "type": "function",
            "name": "award_calm_star",
            "description": "Award a gentle star token on the learner's visual board to celebrate communication or effort.",
            "parameters": {
                "type": "object",
                "properties": {
                    "praise": {"type": "string", "description": "Warm 3-5 word specific praise"}
                },
                "required": ["praise"],
            },
        },
    ]

    return {
        "ephemeral_token": token,
        "expires_at": sec.get("expires_at"),
        "ws_url": "wss://api.x.ai/v1/realtime?model=grok-voice-latest",
        "model": "grok-voice-3.0",
        "voice": realtime_voice,
        "instructions": instructions,
        # Autism-tuned Server VAD: 1100ms silence patience so slower speech & pauses are NEVER interrupted!
        "turn_detection": {
            "type": "server_vad",
            "threshold": 0.78,
            "silence_duration_ms": 1100,
            "prefix_padding_ms": 400,
        },
        "tools": tools,
    }


async def _synth_openai(text: str, api_key: str, rate: float) -> tuple[bytes, str, str]:
    async with httpx.AsyncClient(timeout=20.0) as client:
        r = await client.post(
            "https://api.openai.com/v1/audio/speech",
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            json={
                "model": "tts-1-hd",
                "voice": "nova",
                "input": text,
                "speed": min(1.2, max(0.7, float(rate))),
                "response_format": "mp3",
            },
        )
        if r.status_code != 200 or len(r.content) < 512:
            raise RuntimeError(f"OpenAI TTS HTTP {r.status_code}")
        return r.content, "audio/mpeg", "openai:nova"


def _normalize_dialect(dialect: str | None) -> str:
    clean = (dialect or "").strip().lower()
    return clean if clean in VALID_DIALECTS else ""


def _resolve_locked_academic_voice(lang: str, voice_id: str, dialect: str | None = None) -> str:
    if lang == "ar":
        norm_dialect = _normalize_dialect(dialect)
        if norm_dialect:
            return DIALECT_EDGE_AR_MAP[norm_dialect]
        return LOCKED_ACADEMIC_AR_MAP.get(voice_id, EDGE_FALLBACK_AR)
    return LOCKED_ACADEMIC_EN_MAP.get(voice_id, EDGE_FALLBACK_EN)


async def _synth_locked_academic(
    text: str,
    lang: str,
    voice_id: str,
    rate: float,
    dialect: str | None = None,
) -> tuple[bytes, str, str]:
    """Deterministic, unlimited-RPS Edge-TTS neural voice with regional Arabic dialect support."""
    primary_voice = _resolve_locked_academic_voice(lang, voice_id, dialect)
    candidate_voices: list[str] = [primary_voice]
    if lang == "ar":
        for fb in (EDGE_FALLBACK_AR, EDGE_SECONDARY_FALLBACK_AR):
            if fb not in candidate_voices:
                candidate_voices.append(fb)
    elif EDGE_FALLBACK_EN not in candidate_voices:
        candidate_voices.append(EDGE_FALLBACK_EN)

    academic_rate = _rate_to_edge_percent(min(1.05, max(0.75, float(rate) * 0.96)))
    last_err: Exception | None = None

    for chosen_edge_voice in candidate_voices:
        try:
            comm = edge_tts.Communicate(text=text, voice=chosen_edge_voice, rate=academic_rate)
            chunks: list[bytes] = []
            async for chunk in comm.stream():
                if chunk.get("type") == "audio" and chunk.get("data"):
                    chunks.append(chunk["data"])
            audio = b"".join(chunks)
            if len(audio) >= 512:
                return audio, "audio/mpeg", f"locked_academic:{chosen_edge_voice}"
            last_err = RuntimeError(f"Locked academic voice returned empty audio ({chosen_edge_voice})")
        except Exception as exc:
            last_err = exc
            continue

    raise RuntimeError(str(last_err or f"Locked academic voice failed ({primary_voice})"))


async def _synth_edge_fallback(
    text: str, lang: str, rate: float, dialect: str | None = None
) -> tuple[bytes, str, str]:
    return await _synth_locked_academic(text, lang, DEFAULT_VOICE_EN, rate, dialect=dialect)


async def synthesize_speech(
    text: str,
    lang: str = "en",
    rate: float = 0.9,
    voice_en: str | None = None,
    voice_ar: str | None = None,
    provider: str = "gemini",
    provider_keys: dict[str, str] | None = None,
    dialect: str | None = None,
) -> tuple[bytes, str, str]:
    """Synthesize academic speech respecting explicit provider & optional Arabic regional dialect."""
    clean_text = _clean_text_for_speech(text)
    if not clean_text:
        raise ValueError("Text must not be empty")

    norm_lang = "ar" if lang == "ar" else "en"
    norm_dialect = _normalize_dialect(dialect) if norm_lang == "ar" else ""
    raw_voice = (voice_ar if norm_lang == "ar" else voice_en) or ""
    raw_voice = raw_voice.strip()
    keys = provider_keys or {}
    custom_grok_vid = (keys.get("grok_voice_id") or "").strip()

    # Accept built-in catalog IDs, native Grok IDs (`eve`, `ara`, `rex`, `sal`), OR custom cloned voice IDs!
    if raw_voice in VALID_VOICES or raw_voice.lower() in NATIVE_GROK_VOICES:
        chosen_voice = raw_voice
    elif raw_voice and re.fullmatch(r"[a-zA-Z0-9_\-]{4,64}", raw_voice):
        chosen_voice = raw_voice
    else:
        chosen_voice = DEFAULT_VOICE_EN

    req_provider = (provider or "").strip().lower()
    has_elevenlabs = is_valid_elevenlabs_key(keys.get("elevenlabs_api_key", ""))
    has_grok = bool((keys.get("grok_api_key") or "").strip())
    has_openai = bool((keys.get("openai_api_key") or "").strip())
    has_gemini = bool(_get_gemini_key_pool(keys))

    # Grok (`eve` + custom cloned voices) is the #1 primary voice engine whenever configured,
    # while still honoring explicit provider selections (`neural_free`, `elevenlabs`, `gemini`, `openai`).
    if req_provider == "neural_free":
        active_engine = "locked_academic"
    elif req_provider == "grok":
        active_engine = "grok" if has_grok else ("elevenlabs" if has_elevenlabs else "locked_academic")
    elif req_provider == "elevenlabs":
        active_engine = "elevenlabs" if has_elevenlabs else ("grok" if has_grok else "locked_academic")
    elif req_provider == "openai":
        active_engine = "openai" if has_openai else ("grok" if has_grok else "locked_academic")
    elif req_provider == "gemini":
        active_engine = "gemini" if has_gemini else ("grok" if has_grok else "locked_academic")
    else:
        if has_grok:
            active_engine = "grok"
        elif has_elevenlabs:
            active_engine = "elevenlabs"
        elif has_gemini:
            active_engine = "gemini"
        else:
            active_engine = "locked_academic"

    locked_voice_id = _resolve_locked_academic_voice(norm_lang, chosen_voice, norm_dialect)
    custom_el_vid = (keys.get("elevenlabs_voice_id") or "").strip()
    if custom_el_vid == DEFAULT_ELEVENLABS_VOICE_ID:
        custom_el_vid = ""

    cache_key = hashlib.sha256(
        f"v8_grok_primary|{active_engine}|{norm_lang}|{norm_dialect}|{chosen_voice}|{custom_grok_vid}|{round(float(rate), 2)}|{custom_el_vid}|{clean_text}".encode(
            "utf-8"
        )
    ).hexdigest()
    cache_dir = _get_cache_dir()
    wav_cache = cache_dir / f"{cache_key}.wav"
    mp3_cache = cache_dir / f"{cache_key}.mp3"

    if wav_cache.is_file() and wav_cache.stat().st_size > 1024:
        return wav_cache.read_bytes(), "audio/wav", f"{active_engine}:{chosen_voice}:cached"
    if mp3_cache.is_file() and mp3_cache.stat().st_size > 512:
        cached_label = (
            f"locked_academic:{locked_voice_id}"
            if active_engine == "locked_academic"
            else f"{active_engine}:{chosen_voice}:cached"
        )
        return mp3_cache.read_bytes(), "audio/mpeg", cached_label

    audio_bytes: bytes | None = None
    mime_type = "audio/wav"
    used_engine = ""

    try:
        if active_engine == "elevenlabs":
            audio_bytes, mime_type, used_engine = await _synth_elevenlabs(
                clean_text,
                keys["elevenlabs_api_key"],
                chosen_voice,
                norm_lang,
                custom_el_vid or None,
            )
        elif active_engine == "grok":
            audio_bytes, mime_type, used_engine = await _synth_grok(
                clean_text,
                keys["grok_api_key"],
                chosen_voice,
                norm_lang,
                custom_grok_vid or None,
            )
        elif active_engine == "openai":
            audio_bytes, mime_type, used_engine = await _synth_openai(
                clean_text, keys["openai_api_key"], rate
            )
        elif active_engine == "gemini":
            audio_bytes, mime_type, used_engine = await _synth_gemini_structured(
                clean_text, keys, chosen_voice, norm_lang
            )
        else:
            audio_bytes, mime_type, used_engine = await _synth_locked_academic(
                clean_text, norm_lang, chosen_voice, rate, dialect=norm_dialect
            )
    except Exception:
        audio_bytes = None

    used_emergency_fallback = False
    if audio_bytes is None:
        used_emergency_fallback = active_engine != "locked_academic"
        audio_bytes, mime_type, used_engine = await _synth_locked_academic(
            clean_text, norm_lang, chosen_voice, rate, dialect=norm_dialect
        )

    if not used_emergency_fallback:
        try:
            target_cache = wav_cache if "wav" in mime_type else mp3_cache
            target_cache.write_bytes(audio_bytes)
        except OSError:
            pass

    return audio_bytes, mime_type, used_engine
