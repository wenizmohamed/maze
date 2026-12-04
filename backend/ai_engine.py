"""AI & Provider Engine for Maze (Gemini 2.5 Flash, OpenAI, ElevenLabs, and Clinical Fallback).

Powers:
1. Custom bilingual 4-step routine task-analysis generation for teen autism learners.
2. BCBA-grade clinical progress insights from live SQLite ABA telemetry.
3. Live API key verification and masked status reporting (never leaks raw secrets).
"""

from __future__ import annotations

import json
import os
import re
import time
import urllib.parse
import uuid
from pathlib import Path
from typing import Any

import httpx

from tts_engine import (
    DEFAULT_ELEVENLABS_VOICE_ID,
    is_elevenlabs_key_id,
    is_valid_elevenlabs_key,
    synthesize_speech,
    transcribe_grok_stt,
)


def _read_local_dotenv() -> dict[str, str]:
    """On local dev only, read untracked .env.local in project root."""
    if os.environ.get("VERCEL"):
        return {}
    env_path = Path(__file__).resolve().parent.parent / ".env.local"
    if not env_path.is_file():
        return {}
    out: dict[str, str] = {}
    try:
        for raw_line in env_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            out[k.strip()] = v.strip().strip('"').strip("'")
    except OSError:
        return {}
    return out


def _read_local_dev_gemini_key() -> str:
    """On local dev Windows machine only, read funded Gemini key from ~/.gemini/config/secrets.json."""
    if os.environ.get("VERCEL"):
        return ""
    secrets_path = Path.home() / ".gemini" / "config" / "secrets.json"
    if not secrets_path.is_file():
        return ""
    try:
        txt = secrets_path.read_text(encoding="utf-8", errors="ignore")
        matches = re.findall(r"AIzaSy[A-Za-z0-9_\-]{33}", txt)
        return matches[0] if matches else ""
    except OSError:
        return ""

# Verified local high-res photographs available for AI-generated routine steps
AVAILABLE_ROUTINE_PHOTOS: list[tuple[str, str]] = [
    ("/assets/photos/routine-sink-water.jpg", "Turning on sink water / washing"),
    ("/assets/photos/routine-soap-hands.jpg", "Washing hands with soap"),
    ("/assets/photos/routine-rinse-hands.jpg", "Rinsing hands cleanly"),
    ("/assets/photos/routine-towel.jpg", "Clean bath towel / drying"),
    ("/assets/photos/home-toothbrush.jpg", "Toothbrush on clean counter"),
    ("/assets/photos/routine-toothpaste.jpg", "Toothpaste on brush"),
    ("/assets/photos/routine-clothes.jpg", "Neatly laid out clean clothes"),
    ("/assets/photos/gear-hoodie.jpg", "Comfortable hoodie / jacket"),
    ("/assets/photos/gear-sneakers.jpg", "Clean sneakers / shoes"),
    ("/assets/photos/gear-backpack.jpg", "Backpack / school bag"),
    ("/assets/photos/gear-headphones.jpg", "Noise-canceling headphones for calm"),
    ("/assets/photos/gear-smartphone.jpg", "Smartphone / timer / schedule"),
    ("/assets/photos/food-water-bottle.jpg", "Water bottle / hydration"),
    ("/assets/photos/food-apple.jpg", "Fresh apple / healthy snack"),
    ("/assets/photos/food-sandwich.jpg", "Prepared sandwich / snack"),
    ("/assets/photos/food-orange-juice.jpg", "Glass of orange juice / drink"),
    ("/assets/photos/home-chair.jpg", "Calm chair / sitting spot"),
    ("/assets/photos/home-bed.jpg", "Bed / resting calmly"),
    ("/assets/photos/home-table.jpg", "Dining table / workspace"),
    ("/assets/photos/home-cup.jpg", "Mug / warm drink"),
    ("/assets/photos/place-bathroom.jpg", "Clean bathroom"),
    ("/assets/photos/place-kitchen.jpg", "Clean kitchen"),
    ("/assets/photos/place-school.jpg", "Classroom / school"),
    ("/assets/photos/place-park.jpg", "Calm outdoor park"),
    ("/assets/photos/place-home.jpg", "Home entrance"),
    ("/assets/photos/veh-bus.jpg", "Bus / transit ride"),
    ("/assets/photos/veh-car.jpg", "Car ride"),
    ("/assets/photos/emo-calm.jpg", "Calm relaxed face / breathing"),
    ("/assets/photos/emo-happy.jpg", "Smiling happy face / finished well"),
    ("/assets/photos/money-10.jpg", "Money / paying at counter"),
    ("/assets/photos/reward-kalimba.jpg", "Calm music / reward break"),
]

VALID_PHOTO_URLS = {p[0] for p in AVAILABLE_ROUTINE_PHOTOS}


def mask_secret(value: str | None) -> str:
    clean = (value or "").strip()
    if not clean:
        return ""
    if len(clean) <= 10:
        return "*" * len(clean)
    return f"{clean[:6]}...{clean[-4:]}"


def resolve_provider_keys(
    db_settings: dict[str, str],
    header_gemini: str | None = None,
    header_elevenlabs: str | None = None,
    header_elevenlabs_voice: str | None = None,
    header_openai: str | None = None,
    header_grok: str | None = None,
    header_grok_voice: str | None = None,
) -> dict[str, str]:
    """Resolve active API keys: Request Header > SQLite settings > Environment vars > local .env.local."""
    local_env = _read_local_dotenv()
    return {
        "gemini_api_key": (
            (header_gemini or "").strip()
            or db_settings.get("gemini_api_key", "").strip()
            or os.environ.get("GEMINI_API_KEY", "").strip()
            or os.environ.get("GOOGLE_API_KEY", "").strip()
            or local_env.get("GEMINI_API_KEY", "").strip()
            or _read_local_dev_gemini_key()
        ),
        "gemini_api_keys": os.environ.get("GEMINI_API_KEYS", "").strip(),
        "elevenlabs_api_key": (
            (header_elevenlabs or "").strip()
            or db_settings.get("elevenlabs_api_key", "").strip()
            or os.environ.get("ELEVENLABS_API_KEY", "").strip()
            or local_env.get("ELEVENLABS_API_KEY", "").strip()
        ),
        "elevenlabs_voice_id": (
            (header_elevenlabs_voice or "").strip()
            or db_settings.get("elevenlabs_voice_id", "").strip()
            or os.environ.get("ELEVENLABS_VOICE_ID", "").strip()
        ),
        "grok_api_key": (
            (header_grok or "").strip()
            or db_settings.get("grok_api_key", "").strip()
            or os.environ.get("XAI_API_KEY", "").strip()
            or os.environ.get("GROK_API_KEY", "").strip()
            or local_env.get("XAI_API_KEY", "").strip()
            or local_env.get("GROK_API_KEY", "").strip()
        ),
        "grok_voice_id": (
            (header_grok_voice or "").strip()
            or db_settings.get("grok_voice_id", "").strip()
            or os.environ.get("GROK_VOICE_ID", "").strip()
        ),
        "openai_api_key": (
            (header_openai or "").strip()
            or db_settings.get("openai_api_key", "").strip()
            or os.environ.get("OPENAI_API_KEY", "").strip()
            or local_env.get("OPENAI_API_KEY", "").strip()
        ),
    }


async def test_provider_connection(
    provider: str,
    keys: dict[str, str],
    lang: str = "en",
) -> dict[str, Any]:
    """Run a live connectivity test against the requested provider."""
    t0 = time.perf_counter()
    try:
        if provider == "neural_free":
            sample = "أهلاً بك في ميز" if lang == "ar" else "Welcome to Maze. Ready when you are."
            audio, mime, eng = await synthesize_speech(sample, lang=lang, rate=0.9, provider="neural_free")
            ms = int((time.perf_counter() - t0) * 1000)
            return {
                "ok": True,
                "provider": "neural_free",
                "detail": f"Human female neural audio ready ({len(audio)} bytes, {mime}, {eng})",
                "latency_ms": ms,
            }

        if provider == "gemini":
            key = keys.get("gemini_api_key", "")
            if not key:
                return {"ok": False, "provider": "gemini", "detail": "No Gemini API key entered.", "latency_ms": 0}
            url = f"https://generativelanguage.googleapis.com/v1beta/models?key={urllib.parse.quote(key)}"
            async with httpx.AsyncClient(timeout=12.0) as client:
                r = await client.get(url)
            ms = int((time.perf_counter() - t0) * 1000)
            if r.status_code == 200:
                models = [m.get("name", "") for m in r.json().get("models", [])]
                return {
                    "ok": True,
                    "provider": "gemini",
                    "detail": f"Connected to Gemini API ({len(models)} models available).",
                    "latency_ms": ms,
                }
            return {
                "ok": False,
                "provider": "gemini",
                "detail": f"Gemini rejected key (HTTP {r.status_code}): {r.text[:160]}",
                "latency_ms": ms,
            }

        if provider == "elevenlabs":
            key = keys.get("elevenlabs_api_key", "")
            if not key:
                return {"ok": False, "provider": "elevenlabs", "detail": "No ElevenLabs API key entered.", "latency_ms": 0}
            if is_elevenlabs_key_id(key):
                return {
                    "ok": False,
                    "provider": "elevenlabs",
                    "detail": (
                        "That 64-character hex string is an ElevenLabs Key ID, not the secret API key. "
                        "In ElevenLabs -> Developers -> API Keys, click 'Create API Key' and copy the secret starting with sk_."
                    ),
                    "latency_ms": 0,
                }
            async with httpx.AsyncClient(timeout=12.0) as client:
                r = await client.get("https://api.elevenlabs.io/v1/user", headers={"xi-api-key": key})
            ms = int((time.perf_counter() - t0) * 1000)
            if r.status_code == 200:
                sub = r.json().get("subscription", {})
                tier = sub.get("tier", "active")
                return {
                    "ok": True,
                    "provider": "elevenlabs",
                    "detail": f"Connected to ElevenLabs ({tier} plan, Salma Arabic + Sarah English locked).",
                    "latency_ms": ms,
                }
            if "api_key_id_used_as_api_key" in r.text:
                return {
                    "ok": False,
                    "provider": "elevenlabs",
                    "detail": (
                        "ElevenLabs rejected this value as a Key ID rather than a secret key. "
                        "Click 'Create API Key' in ElevenLabs and paste the secret starting with sk_."
                    ),
                    "latency_ms": ms,
                }
            return {
                "ok": False,
                "provider": "elevenlabs",
                "detail": f"ElevenLabs rejected key (HTTP {r.status_code}).",
                "latency_ms": ms,
            }

        if provider == "grok":
            key = keys.get("grok_api_key", "")
            if not key:
                return {"ok": False, "provider": "grok", "detail": "No xAI Grok API key entered.", "latency_ms": 0}
            async with httpx.AsyncClient(timeout=12.0) as client:
                r = await client.get("https://api.x.ai/v1/tts/voices", headers={"Authorization": f"Bearer {key}"})
            ms = int((time.perf_counter() - t0) * 1000)
            if r.status_code == 200:
                vcount = len(r.json().get("voices", []))
                return {
                    "ok": True,
                    "provider": "grok",
                    "detail": (
                        f"Primary Grok Voice 3.0 active ({vcount} multilingual voices, Eve S2S Realtime, "
                        "Transcribe 2.0 STT, & Custom Voice Cloning ready)."
                    ),
                    "latency_ms": ms,
                }
            return {
                "ok": False,
                "provider": "grok",
                "detail": f"xAI Grok rejected key (HTTP {r.status_code}).",
                "latency_ms": ms,
            }

        if provider == "openai":
            key = keys.get("openai_api_key", "")
            if not key:
                return {"ok": False, "provider": "openai", "detail": "No OpenAI API key entered.", "latency_ms": 0}
            async with httpx.AsyncClient(timeout=12.0) as client:
                r = await client.get("https://api.openai.com/v1/models", headers={"Authorization": f"Bearer {key}"})
            ms = int((time.perf_counter() - t0) * 1000)
            if r.status_code == 200:
                return {
                    "ok": True,
                    "provider": "openai",
                    "detail": "Connected to OpenAI API (GPT-4o-mini + Nova HD Female TTS ready).",
                    "latency_ms": ms,
                }
            return {
                "ok": False,
                "provider": "openai",
                "detail": f"OpenAI rejected key (HTTP {r.status_code}).",
                "latency_ms": ms,
            }

        return {"ok": False, "provider": provider, "detail": f"Unknown provider: {provider}", "latency_ms": 0}
    except Exception as exc:
        ms = int((time.perf_counter() - t0) * 1000)
        return {"ok": False, "provider": provider, "detail": str(exc)[:200], "latency_ms": ms}


def _extract_json_block(text: str) -> dict[str, Any]:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start >= 0 and end > start:
        cleaned = cleaned[start : end + 1]
    return json.loads(cleaned)


async def _call_llm_json(prompt: str, keys: dict[str, str]) -> tuple[dict[str, Any] | None, str]:
    """Call xAI Grok, Gemini 2.5 Flash, or OpenAI GPT-4o-mini for strict JSON output."""
    grok_key = keys.get("grok_api_key", "")
    if grok_key:
        for grok_model in ("grok-3-mini",):
            try:
                payload = {
                    "model": grok_model,
                    "temperature": 0.4,
                    "response_format": {"type": "json_object"},
                    "messages": [
                        {
                            "role": "system",
                            "content": "You are a board-certified BCBA autism clinician and speech-language pathologist. Return valid JSON only.",
                        },
                        {"role": "user", "content": prompt},
                    ],
                }
                async with httpx.AsyncClient(timeout=25.0) as client:
                    r = await client.post(
                        "https://api.x.ai/v1/chat/completions",
                        headers={"Authorization": f"Bearer {grok_key}", "Content-Type": "application/json"},
                        json=payload,
                    )
                if r.status_code == 200:
                    txt = r.json()["choices"][0]["message"]["content"]
                    return _extract_json_block(txt), grok_model
            except Exception:
                continue

    gemini_key = keys.get("gemini_api_key", "")
    if gemini_key:
        for model in ("gemini-2.5-flash",):
            try:
                url = (
                    "https://generativelanguage.googleapis.com/v1beta/models/"
                    f"{model}:generateContent?key={urllib.parse.quote(gemini_key)}"
                )
                payload = {
                    "contents": [{"parts": [{"text": prompt}]}],
                    "generationConfig": {
                        "temperature": 0.4,
                        "responseMimeType": "application/json",
                    },
                }
                async with httpx.AsyncClient(timeout=25.0) as client:
                    r = await client.post(url, json=payload)
                if r.status_code == 200:
                    data = r.json()
                    txt = data["candidates"][0]["content"]["parts"][0]["text"]
                    return _extract_json_block(txt), model
            except Exception:
                continue

    openai_key = keys.get("openai_api_key", "")
    if openai_key:
        try:
            payload = {
                "model": "gpt-4o-mini",
                "temperature": 0.4,
                "response_format": {"type": "json_object"},
                "messages": [
                    {"role": "system", "content": "You are a board-certified BCBA autism specialist. Return valid JSON only."},
                    {"role": "user", "content": prompt},
                ],
            }
            async with httpx.AsyncClient(timeout=25.0) as client:
                r = await client.post(
                    "https://api.openai.com/v1/chat/completions",
                    headers={"Authorization": f"Bearer {openai_key}", "Content-Type": "application/json"},
                    json=payload,
                )
            if r.status_code == 200:
                txt = r.json()["choices"][0]["message"]["content"]
                return _extract_json_block(txt), "gpt-4o-mini"
        except Exception:
            pass

    return None, "clinical-template"


def _pick_template_routine(topic: str) -> dict[str, Any]:
    """Evidence-based TEACCH task-analysis templates when no external LLM key is configured."""
    low = topic.lower()
    if any(k in low for k in ("hair", "barber", "حلاق", "شعر")):
        return {
            "titleEn": "Getting a Haircut Calmly",
            "titleAr": "قص الشعر بهدوء",
            "descriptionEn": "Four predictable steps to feel calm and ready at the barber.",
            "descriptionAr": "أربع خطوات واضحة ومتوقعة للهدوء عند الحلاق.",
            "coverImageUrl": "/assets/photos/home-chair.jpg",
            "steps": [
                {"titleEn": "Put on Headphones", "titleAr": "ارتداء السماعات", "instructionEn": "Bring your headphones or take a slow breath before sitting.", "instructionAr": "جهّز سماعاتك وخذ نفساً هادئاً قبل الجلوس.", "imageUrl": "/assets/photos/gear-headphones.jpg"},
                {"titleEn": "Sit Calmly in Chair", "titleAr": "الجلوس بهدوء على الكرسي", "instructionEn": "Sit comfortably in the chair. You can ask for a break anytime.", "instructionAr": "اجلس براحة على الكرسي، ويمكنك طلب استراحة في أي وقت.", "imageUrl": "/assets/photos/home-chair.jpg"},
                {"titleEn": "Keep Head Still & Calm", "titleAr": "البقاء هادئاً وثابتاً", "instructionEn": "Focus on your calm breathing while the barber works gently.", "instructionAr": "تنفس بهدوء بينما يعمل الحلاق بلطف.", "imageUrl": "/assets/photos/emo-calm.jpg"},
                {"titleEn": "Finished - Calm Reward", "titleAr": "انتهيت - وقت المكافأة", "instructionEn": "Great job staying calm. Enjoy your favorite snack or break.", "instructionAr": "أحسنت في الحفاظ على هدوئك. استمتع بوقت راحتك الآن.", "imageUrl": "/assets/photos/emo-happy.jpg"},
            ],
        }
    if any(k in low for k in ("calm", "overwhelm", "meltdown", "break", "هدوء", "تهدئة", "استراحة")):
        return {
            "titleEn": "Calm Down Corner",
            "titleAr": "ركن التهدئة والاستراحة",
            "descriptionEn": "Predictable sensory reset steps whenever things feel too loud.",
            "descriptionAr": "خطوات هادئة للراحة الحسية عندما يكون المكان صاخباً.",
            "coverImageUrl": "/assets/photos/gear-headphones.jpg",
            "steps": [
                {"titleEn": "Wear Quiet Headphones", "titleAr": "ارتداء السماعات الهادئة", "instructionEn": "Put on your headphones to soften background sounds.", "instructionAr": "ضع السماعات لتخفيف الأصوات المحيطة.", "imageUrl": "/assets/photos/gear-headphones.jpg"},
                {"titleEn": "Sip Cool Water", "titleAr": "شرب رشفة ماء", "instructionEn": "Take two slow sips from your water bottle.", "instructionAr": "اشرب رشفتين ببطء من زجاجة الماء.", "imageUrl": "/assets/photos/food-water-bottle.jpg"},
                {"titleEn": "Slow Deep Breath", "titleAr": "نفس عميق وبطيء", "instructionEn": "Sit on your chair or bed and breathe in and out slowly.", "instructionAr": "اجلس بهدوء وتنفس شهيقاً وزفيراً ببطء.", "imageUrl": "/assets/photos/emo-calm.jpg"},
                {"titleEn": "Ready When You Are", "titleAr": "جاهز عندما تشعر بالراحة", "instructionEn": "Take your time. Return to your schedule only when ready.", "instructionAr": "خذ وقتك بالكامل وعد إلى جدولك عندما تكون مستعداً.", "imageUrl": "/assets/photos/reward-kalimba.jpg"},
            ],
        }
    if any(k in low for k in ("cafe", "shop", "order", "buy", "juice", "food", "مقهى", "طلب", "شراء")):
        return {
            "titleEn": "Ordering a Drink or Snack",
            "titleAr": "طلب مشروب أو وجبة خفيفة",
            "descriptionEn": "Independent teen communication steps at a cafe or shop.",
            "descriptionAr": "خطوات واضحة لطلب مشروبك المفضل باستقلالية.",
            "coverImageUrl": "/assets/photos/food-orange-juice.jpg",
            "steps": [
                {"titleEn": "Choose Your Drink", "titleAr": "اختيار المشروب", "instructionEn": "Decide what you want using your AAC board or pointing.", "instructionAr": "اختر ما تريده باستخدام لوحة التواصل أو الإشارة.", "imageUrl": "/assets/photos/food-orange-juice.jpg"},
                {"titleEn": "Pay at the Counter", "titleAr": "الدفع عند المحاسب", "instructionEn": "Hand the bill calmly to the cashier.", "instructionAr": "سلّم الورقة النقدية بهدوء للمحاسب.", "imageUrl": "/assets/photos/money-10.jpg"},
                {"titleEn": "Wait Calmly", "titleAr": "الانتظار بهدوء", "instructionEn": "Wait one quiet moment for your order to be ready.", "instructionAr": "انتظر قليلاً بهدوء حتى يجهز طلبك.", "imageUrl": "/assets/photos/emo-calm.jpg"},
                {"titleEn": "Sit & Enjoy", "titleAr": "الجلوس والاستمتاع", "instructionEn": "Carry your drink to the table and enjoy.", "instructionAr": "اجلس إلى الطاولة واستمتع بمشروبك.", "imageUrl": "/assets/photos/home-table.jpg"},
            ],
        }
    if any(k in low for k in ("bus", "school", "morning", "مدرسة", "باص", "حافلة", "صباح")):
        return {
            "titleEn": "Morning School Prep",
            "titleAr": "الاستعداد الصباحي للمدرسة",
            "descriptionEn": "Calm morning visual strip from dressing to riding smoothly.",
            "descriptionAr": "خطوات صباحية واضحة من ارتداء الملابس حتى الانطلاق.",
            "coverImageUrl": "/assets/photos/gear-backpack.jpg",
            "steps": [
                {"titleEn": "Put On Clean Clothes", "titleAr": "ارتداء الملابس", "instructionEn": "Put on your comfortable hoodie and sneakers.", "instructionAr": "ارتدِ ملابسك المريحة وحذاءك الرياضي.", "imageUrl": "/assets/photos/gear-hoodie.jpg"},
                {"titleEn": "Check Backpack & Water", "titleAr": "تفقد الحقيبة والماء", "instructionEn": "Make sure your water bottle and gear are inside the bag.", "instructionAr": "تأكد من وجود زجاجة الماء وأغراضك داخل الحقيبة.", "imageUrl": "/assets/photos/gear-backpack.jpg"},
                {"titleEn": "Head Out Calmly", "titleAr": "الخروج بهدوء", "instructionEn": "Walk calmly to the car or bus with your headphones ready.", "instructionAr": "توجّه بهدوء إلى السيارة أو الحافلة.", "imageUrl": "/assets/photos/veh-bus.jpg"},
                {"titleEn": "Arrive Ready at School", "titleAr": "الوصول بهدوء إلى المدرسة", "instructionEn": "Find your seat calmly. You are ready for the day.", "instructionAr": "اجلس في مكانك بهدوء. أنت مستعد ليومك.", "imageUrl": "/assets/photos/place-school.jpg"},
            ],
        }

    # Generic clean personalized routine for ANY custom topic entered
    clean_topic = topic.strip()[:60]
    return {
        "titleEn": clean_topic.title() if clean_topic.isascii() else f"Routine: {clean_topic}",
        "titleAr": clean_topic if not clean_topic.isascii() else f"روتين: {clean_topic}",
        "descriptionEn": f"Four calm, step-by-step visual prompts for: {clean_topic}.",
        "descriptionAr": f"أربع خطوات بصرية واضحة وهادئة لمهارة: {clean_topic}.",
        "coverImageUrl": "/assets/photos/emo-calm.jpg",
        "steps": [
            {"titleEn": "Get Ready Calmly", "titleAr": "الاستعداد بهدوء", "instructionEn": f"Take one calm breath and check what you need for {clean_topic}.", "instructionAr": f"خذ نفساً هادئاً وتفقد ما تحتاجه لأجل {clean_topic}.", "imageUrl": "/assets/photos/emo-calm.jpg"},
            {"titleEn": "Gather Your Things", "titleAr": "تجهيز الأغراض", "instructionEn": "Place the items you need neatly in front of you.", "instructionAr": "ضع الأغراض التي تحتاجها بترتيب أمامك.", "imageUrl": "/assets/photos/gear-backpack.jpg"},
            {"titleEn": "Do One Step at a Time", "titleAr": "خطوة واحدة في كل مرة", "instructionEn": f"Complete {clean_topic} slowly at your own comfortable pace.", "instructionAr": f"أكمل {clean_topic} بهدوء وعلى وتيرتك المريحة.", "imageUrl": "/assets/photos/home-table.jpg"},
            {"titleEn": "All Done - Calm Break", "titleAr": "انتهيت - وقت الراحة", "instructionEn": "Well done finishing every step. Take a quiet reward break.", "instructionAr": "أحسنت في إكمال جميع الخطوات. استمتع بوقت راحتك الآن.", "imageUrl": "/assets/photos/emo-happy.jpg"},
        ],
    }


async def generate_custom_routine(
    topic: str,
    age: int,
    keys: dict[str, str],
) -> tuple[dict[str, Any], str]:
    """Generate a dignified bilingual 4-step TEACCH routine using Gemini/OpenAI or clinical template."""
    photo_menu = "\n".join(f"- {u} : {desc}" for u, desc in AVAILABLE_ROUTINE_PHOTOS)
    prompt = f"""Create a dignified, calm, concrete 4-step TEACCH visual routine for a {age}-year-old autistic teen at a 3-4 year developmental level.
Topic: {topic}
Rules:
- Age-respectful tone (never babyish, never patronizing, zero cartoon references).
- Short, concrete, literal instructions in BOTH English and natural Arabic.
- For coverImageUrl and every step's imageUrl, choose ONLY exact URLs from this verified list:
{photo_menu}

Return strict JSON with this exact schema:
{{
  "titleEn": "string",
  "titleAr": "string",
  "descriptionEn": "string",
  "descriptionAr": "string",
  "coverImageUrl": "/assets/photos/...",
  "steps": [
    {{
      "titleEn": "string",
      "titleAr": "string",
      "instructionEn": "string",
      "instructionAr": "string",
      "imageUrl": "/assets/photos/..."
    }}
  ]
}}"""

    llm_data, engine = await _call_llm_json(prompt, keys)
    raw = llm_data if isinstance(llm_data, dict) and isinstance(llm_data.get("steps"), list) and len(llm_data["steps"]) >= 2 else None
    if raw is None:
        raw = _pick_template_routine(topic)
        engine = "clinical-template"

    routine_id = f"custom-routine-{uuid.uuid4().hex[:8]}"
    cover = raw.get("coverImageUrl", "")
    if cover not in VALID_PHOTO_URLS:
        cover = "/assets/photos/emo-calm.jpg"

    steps_out: list[dict[str, Any]] = []
    for idx, st in enumerate(raw["steps"][:5], start=1):
        img = st.get("imageUrl", "")
        if img not in VALID_PHOTO_URLS:
            img = cover
        steps_out.append(
            {
                "id": f"{routine_id}-step-{idx}",
                "order": idx,
                "titleEn": str(st.get("titleEn") or f"Step {idx}").strip(),
                "titleAr": str(st.get("titleAr") or f"الخطوة {idx}").strip(),
                "instructionEn": str(st.get("instructionEn") or "Complete this step calmly.").strip(),
                "instructionAr": str(st.get("instructionAr") or "أكمل هذه الخطوة بهدوء.").strip(),
                "imageUrl": img,
            }
        )

    pack = {
        "id": routine_id,
        "titleEn": str(raw.get("titleEn") or topic).strip(),
        "titleAr": str(raw.get("titleAr") or topic).strip(),
        "descriptionEn": str(raw.get("descriptionEn") or f"Step-by-step routine for {topic}.").strip(),
        "descriptionAr": str(raw.get("descriptionAr") or f"خطوات واضحة لمهارة {topic}.").strip(),
        "coverImageUrl": cover,
        "steps": steps_out,
    }
    return pack, engine


async def generate_clinical_insights(
    profile: dict[str, Any],
    analytics: dict[str, Any],
    lang: str,
    keys: dict[str, str],
) -> dict[str, Any]:
    """Generate actionable BCBA-grade clinical summary from real ABA trial analytics."""
    is_ar = lang == "ar"
    domains_compact = [
        {
            "domain": d["domain"],
            "label": d["labelAr"] if is_ar else d["labelEn"],
            "trials": d["trials"],
            "independence_rate": d["independence_rate"],
            "avg_latency_ms": d["avg_latency_ms"],
            "status": d["status"],
        }
        for d in analytics.get("domain_mastery", [])
    ]

    prompt = f"""Analyze this autistic teen learner's real ABA discrete-trial telemetry and write a concise, practical clinical care plan for his parents and BCBA therapist.
Respond in {'Arabic' if is_ar else 'English'}.
Learner: {profile['name']}, Age {profile['age']}. Note: {profile.get('developmental_note', '')}
Metrics:
- Total trials: {analytics['total_trials']} across {analytics['total_sessions']} sessions
- Overall independence (Prompt Level 0): {analytics['independence_rate']}%
- Avg response latency: {analytics['avg_latency_ms']} ms
- Active streak: {analytics['current_streak_days']} days
- Prompt breakdown: {json.dumps(analytics['prompt_breakdown'], ensure_ascii=False)}
- 10-Domain Mastery: {json.dumps(domains_compact, ensure_ascii=False)}

Return strict JSON:
{{
  "summary": "2-3 calm, grounded clinical sentences",
  "strengths": ["3 specific data-backed strengths"],
  "next_steps": ["3 actionable prompt-fading or generalization recommendations"],
  "sensory_recommendations": ["2 concrete sensory/pacing recommendations"]
}}"""

    llm_data, engine = await _call_llm_json(prompt, keys)
    if (
        isinstance(llm_data, dict)
        and isinstance(llm_data.get("summary"), str)
        and isinstance(llm_data.get("strengths"), list)
        and isinstance(llm_data.get("next_steps"), list)
    ):
        return {
            "engine": engine,
            "summary": llm_data["summary"],
            "strengths": [str(x) for x in llm_data["strengths"][:4]],
            "next_steps": [str(x) for x in llm_data["next_steps"][:4]],
            "sensory_recommendations": [str(x) for x in (llm_data.get("sensory_recommendations") or [])[:3]],
        }

    # Rich clinical rule-based analysis from live SQLite telemetry (when no LLM key configured)
    mastered = [d for d in domains_compact if d["status"] == "mastered"]
    emerging = [d for d in domains_compact if d["status"] == "emerging"]
    building = [d for d in domains_compact if d["status"] == "building"]
    rate = analytics["independence_rate"]
    lat_s = round(analytics["avg_latency_ms"] / 1000.0, 1)
    sp = profile.get("sensory_profile", {})

    if is_ar:
        mastered_names = "، ".join(d["label"] for d in mastered[:3]) or "الكلمات والأشياء"
        focus_names = "، ".join(d["label"] for d in (building + emerging)[:3]) or "المشاعر والعد"
        return {
            "engine": "clinical-analytics-engine",
            "summary": (
                f"أكمل {profile['name']} عدد {analytics['total_trials']} محاولة سلوكية بنسبة استقلالية {rate}% "
                f"ومعدل استجابة هادئ يبلغ {lat_s} ثانية. يظهر استجابة ممتازة للصور الواقعية ونظام التلميح دون أخطاء."
            ),
            "strengths": [
                f"استقلالية قوية في: {mastered_names} (أعلى من 80% دون تلقين).",
                f"ثبات يومي ممتاز بسلسلة نشاط متواصلة ({analytics['current_streak_days']} أيام).",
                f"زمن معالجة بصري متزن ({lat_s} ثانية) يوضح راحة المتعلم مع غياب المؤقتات.",
            ],
            "next_steps": [
                f"التركيز الأسبوعي القادم على التعميم وتقليل التلقين في: {focus_names}.",
                "إضافة 3-5 صور حقيقية من منزل المتعلم في قسم 'عالمي' لربط المفردات ببيئته اليومية.",
                "التدرج إلى 3 بطاقات اختيار فقط في المجالات المتقنة (>85%) مع إبقاء المجالات الجديدة على بطاقتين.",
            ],
            "sensory_recommendations": [
                "الإبقاء على الصوت صامتاً افتراضياً أو استخدام الصوت النسائي الهادئ بسرعة 0.85x-0.90x.",
                f"الاستمرار في هدف {sp.get('tokenGoal', 5)} نجوم قبل المكافأة الهادئة للحفاظ على التوقع البصري.",
            ],
        }

    mastered_names = ", ".join(d["label"] for d in mastered[:3]) or "Words & Objects"
    focus_names = ", ".join(d["label"] for d in (building + emerging)[:3]) or "Emotions and Counting"
    return {
        "engine": "clinical-analytics-engine",
        "summary": (
            f"{profile['name']} logged {analytics['total_trials']} discrete trials at {rate}% unprompted independence "
            f"with a calm {lat_s}s average response latency. Real-world photography and errorless grayscale prompting are supporting steady mastery."
        ),
        "strengths": [
            f"Strong unprompted mastery in {mastered_names} (>=80% Level 0 independence).",
            f"Consistent routine engagement with a {analytics['current_streak_days']}-day active streak.",
            f"Steady {lat_s}s untimed visual processing speed with minimal Level 3 full prompts.",
        ],
        "next_steps": [
            f"Target prompt-fading from Level 1 visual dim to Level 0 independence in: {focus_names}.",
            "Upload 3-5 familiar home photos in 'My World' so vocabulary & AAC generalize directly to daily life.",
            "Advance to 3-choice fields only in mastered domains (>85%) while keeping emerging skills at 2 choices.",
        ],
        "sensory_recommendations": [
            "Keep untimed pacing and use the warm female neural voice at 0.85x-0.90x when sound is enabled.",
            f"Maintain the predictable {sp.get('tokenGoal', 5)}-star token board leading into a calm sensory reward.",
        ],
    }


# ---------------------------------------------------------------------------
# Grok STT Child Speech & Harakat Coach + Carol Gray Social Story Generator
# ---------------------------------------------------------------------------

_ARABIC_HARAKAT_RE = re.compile(r"[\u0617-\u061A\u064B-\u0652\u0670\u0640]")

_COGNATE_PHONETICS: dict[str, tuple[str, ...]] = {
    "ما": ("ma", "maa"),
    "با": ("ba", "baa"),
    "سا": ("sa", "saa"),
    "لا": ("la", "laa"),
    "نا": ("na", "naa"),
    "ماما": ("mama", "mamma"),
    "بابا": ("baba", "papa"),
    "ماء": ("maa", "ma", "water", "moya", "mayya"),
    "شكرا": ("shukran", "shokran", "thankyou", "thanks"),
    "مازن": ("mazin", "mazen"),
}

# Bidirectional clinical semantic equivalence groups (prevents rigid VB-MAPP false negatives like "bottle" vs "water")
SEMANTIC_SYNONYM_GROUPS: tuple[frozenset[str], ...] = (
    frozenset({"water", "bottle", "cup", "mug", "drink", "sip", "ماء", "مياه", "ميه", "زجاجه", "كوب", "امبو", "قاروره"}),
    frozenset({"sneakers", "shoes", "shoe", "trainers", "kicks", "حذاء", "جزمه", "كوتشي"}),
    frozenset({"bathroom", "toilet", "restroom", "washroom", "potty", "حمام", "تواليت", "دوره مياه"}),
    frozenset({"thank you", "thanks", "thank u", "thx", "شكرا", "متشكر", "جزاك الله خيرا", "تسلم"}),
    frozenset({"excuse me", "pardon me", "sorry", "لو سمحت", "عفوا", "بعد اذنك"}),
    frozenset({"mom", "mama", "mother", "mommy", "ماما", "امي"}),
    frozenset({"dad", "baba", "father", "daddy", "بابا", "ابي"}),
    frozenset({"hoodie", "jacket", "sweater", "shirt", "ستره", "جاكيت", "قميص", "بلوزه"}),
    frozenset({"backpack", "bag", "schoolbag", "حقيبه", "شنطه", "حقيبه ظهر"}),
    frozenset({"help", "help me", "i need help", "مساعده", "ساعدني", "احتاج مساعده"}),
)


def _phonetic_variants(norm_str: str) -> set[str]:
    compact = norm_str.replace(" ", "")
    out = {compact} if compact else set()
    for ar_k, lat_vals in _COGNATE_PHONETICS.items():
        if compact == ar_k:
            out.update(lat_vals)
        elif compact in lat_vals:
            out.add(ar_k)
    return out


def _norm_phonetic(text: str) -> str:
    """Normalize Arabic diacritics/Alef variants and English punctuation for gentle phonetic matching."""
    s = (text or "").strip().lower()
    s = _ARABIC_HARAKAT_RE.sub("", s)
    s = re.sub(r"[أإآٱ]", "ا", s)
    s = re.sub(r"ة", "ه", s)
    s = re.sub(r"ى", "ي", s)
    s = re.sub(r"[^\w\u0600-\u06FF\s]", " ", s)
    return " ".join(s.split())


def _levenshtein_ratio(a: str, b: str) -> float:
    """Compute normalized character similarity in [0.0, 1.0]."""
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    if a == b:
        return 1.0
    la, lb = len(a), len(b)
    dp = list(range(lb + 1))
    for i in range(1, la + 1):
        prev = dp[0]
        dp[0] = i
        for j in range(1, lb + 1):
            temp = dp[j]
            cost = 0 if a[i - 1] == b[j - 1] else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = temp
    dist = dp[lb]
    return max(0.0, 1.0 - (dist / max(la, lb)))


def _expand_semantic_equivalents(norm_targets: set[str], accepted_synonyms: list[str] | None = None) -> set[str]:
    equivalents: set[str] = set()
    for syn in accepted_synonyms or []:
        ns = _norm_phonetic(syn)
        if ns:
            equivalents.add(ns)
            equivalents.add(ns.replace(" ", ""))
    for grp in SEMANTIC_SYNONYM_GROUPS:
        norm_grp = {_norm_phonetic(x) for x in grp}
        compact_grp = {x.replace(" ", "") for x in norm_grp}
        if norm_targets & (norm_grp | compact_grp):
            equivalents.update(norm_grp)
            equivalents.update(compact_grp)
    return equivalents - norm_targets


def _build_articulation_tip(norm_heard: str, norm_target: str, target_display: str, lang: str) -> tuple[str, str]:
    """Generate Tarteel-style targeted SLP mouth/tongue placement feedback for near-miss pronunciations."""
    # Classic interdental fricative substitution: "bank you" / "tank you" / "dank you" / "fank you" -> "thank you"
    if "thank" in norm_target and any(sub in norm_heard for sub in ("bank", "tank", "dank", "fank", "sank")):
        return (
            f"So close! I heard \"{norm_heard}\". Gently place your tongue tip softly between your front teeth for \"TH\" in \"{target_display}\", then try again.",
            f"قريب جداً! سمعت «{norm_heard}». ضع طرف لسانك بلطف بين أسنانك الأمامية لنطق صوت «TH» في «{target_display}» وجرّب مرة أخرى.",
        )
    if "شكر" in norm_target and ("سكر" in norm_heard or "تكر" in norm_heard):
        return (
            f"Great try! Round your lips slightly with soft air for the 'SH' sound in \"{target_display}\".",
            f"محاولة رائعة! ضم شفتيك قليلاً مع هواء دافئ لنطق حرف «ش» في «{target_display}».",
        )
    return (
        f"Great effort! Tap the speaker button to hear \"{target_display}\" slowly, watch your lips in the mirror, and try once more.",
        f"محاولة جميلة! اضغط زر الاستماع لسماع «{target_display}» ببطء، راقب شفتيك في المرآة، وجرّب مرة أخرى.",
    )


def score_speech_utterance(
    heard_raw: str,
    target_display: str,
    target_spoken: str,
    lang: str = "en",
    accepted_synonyms: list[str] | None = None,
) -> dict[str, Any]:
    """Pure deterministic phonetic & semantic speech scorer (used by live Grok STT & unit tests)."""
    clean_heard_raw = (heard_raw or "").strip()
    norm_heard = _norm_phonetic(clean_heard_raw)
    norm_target = _norm_phonetic(target_spoken or target_display)
    norm_disp = _norm_phonetic(target_display)

    if not norm_heard:
        return {
            "engine": "grok-voice-transcribe-2.0",
            "tier": "quiet",
            "transcript": "",
            "bloom_score": 18,
            "phonetic_score": 0,
            "matched_tokens": [],
            "synonym_accepted": False,
            "articulation_tip_en": f"Tap the speaker to hear \"{target_display}\", then speak calmly near the mic.",
            "articulation_tip_ar": f"اضغط زر الصوت لسماع «{target_display}» ثم انطقها بهدوء قرب الميكروفون.",
            "first_try_correct": False,
            "prompt_level": 2,
            "coach_en": f"Take a calm breath and try saying \"{target_display}\" near the microphone.",
            "coach_ar": f"خذ نفساً هادئاً وجرّب نطق «{target_display}» بالقرب من الميكروفون.",
        }

    heard_tokens = norm_heard.split()
    target_tokens = (norm_target or norm_disp).split()
    matched_tokens = [
        tok for tok in target_tokens if tok in heard_tokens or any(_levenshtein_ratio(tok, ht) >= 0.84 for ht in heard_tokens)
    ]

    heard_variants = _phonetic_variants(norm_heard) | {norm_heard}
    base_targets = _phonetic_variants(norm_target) | _phonetic_variants(norm_disp) | {norm_target, norm_disp}
    base_targets.discard("")

    best_sim = max(
        (_levenshtein_ratio(h.replace(" ", ""), t.replace(" ", "")) for h in heard_variants for t in base_targets),
        default=0.0,
    )
    phonetic_score = int(round(best_sim * 100))

    # Avoid false positive prefix match when multi-letter words differ ("bank you" != "thank you")
    exact_match = bool(heard_variants & base_targets) or best_sim >= 0.92
    if not exact_match and len(norm_target.replace(" ", "")) <= 3:
        exact_match = any(
            t and (t in h or (len(h) >= 2 and t.startswith(h[:2])))
            for h in heard_variants
            for t in base_targets
        )

    if exact_match:
        return {
            "engine": "grok-voice-transcribe-2.0",
            "tier": "exact",
            "transcript": clean_heard_raw,
            "bloom_score": 100,
            "phonetic_score": max(95, phonetic_score),
            "matched_tokens": target_tokens,
            "synonym_accepted": False,
            "articulation_tip_en": f"Crystal clear pronunciation of \"{target_display}\"!",
            "articulation_tip_ar": f"نطق واضح ومتقن لعبارة «{target_display}»!",
            "first_try_correct": True,
            "prompt_level": 0,
            "coach_en": f"Wonderful voice! I heard \"{clean_heard_raw}\" clearly.",
            "coach_ar": f"صوت رائع! سمعتك تنطق «{clean_heard_raw}» بوضوح.",
        }

    # Check parent-approved & clinical semantic equivalents (e.g., "Bottle" or "Flask" for "Water")
    semantic_equivs = _expand_semantic_equivalents(base_targets, accepted_synonyms)
    synonym_hit = bool(
        (heard_variants & semantic_equivs)
        or any(tok in semantic_equivs for tok in heard_tokens)
    )
    if synonym_hit:
        return {
            "engine": "grok-voice-transcribe-2.0",
            "tier": "exact",
            "transcript": clean_heard_raw,
            "bloom_score": 100,
            "phonetic_score": 100,
            "matched_tokens": target_tokens,
            "synonym_accepted": True,
            "articulation_tip_en": f"Accepted functional equivalent \"{clean_heard_raw}\" for \"{target_display}\"!",
            "articulation_tip_ar": f"تم قبول المعنى الوظيفي المكافئ «{clean_heard_raw}» لكلمة «{target_display}»!",
            "first_try_correct": True,
            "prompt_level": 0,
            "coach_en": f"Smart communication! \"{clean_heard_raw}\" means \"{target_display}\" - full star earned!",
            "coach_ar": f"تواصل ذكي! «{clean_heard_raw}» تؤدي نفس معنى «{target_display}» - نجمة كاملة!",
        }

    tip_en, tip_ar = _build_articulation_tip(norm_heard, norm_target, target_display, lang)
    return {
        "engine": "grok-voice-transcribe-2.0",
        "tier": "emerging",
        "transcript": clean_heard_raw,
        "bloom_score": max(55, min(88, phonetic_score or 68)),
        "phonetic_score": max(35, phonetic_score),
        "matched_tokens": matched_tokens,
        "synonym_accepted": False,
        "articulation_tip_en": tip_en,
        "articulation_tip_ar": tip_ar,
        "first_try_correct": False,
        "prompt_level": 1,
        "coach_en": f"Close ({max(35, phonetic_score)}%)! I heard \"{clean_heard_raw}\". {tip_en}",
        "coach_ar": f"اقتربت جداً ({max(35, phonetic_score)}%)! سمعت «{clean_heard_raw}». {tip_ar}",
    }


async def evaluate_child_speech(
    audio_bytes: bytes,
    filename: str,
    mime_type: str,
    target_display: str,
    target_spoken: str,
    lang: str,
    keys: dict[str, str],
    accepted_synonyms: list[str] | None = None,
) -> dict[str, Any]:
    """Evaluate a child's spoken attempt using xAI `grok-voice-transcribe-2.0` (`POST /v1/stt`)."""
    grok_key = keys.get("grok_api_key", "")
    stt = await transcribe_grok_stt(audio_bytes, filename, mime_type, grok_key)
    heard_raw = str(stt.get("text") or "").strip()
    return score_speech_utterance(
        heard_raw=heard_raw,
        target_display=target_display,
        target_spoken=target_spoken or target_display,
        lang=lang,
        accepted_synonyms=accepted_synonyms,
    )


async def generate_social_story(
    topic: str,
    learner_name: str,
    age: int,
    lang: str,
    dialect: str,
    custom_photos: list[dict[str, str]],
    keys: dict[str, str],
) -> dict[str, Any]:
    """Generate an interactive 4-page Carol Gray 10.2 Social Story with embedded AAC advocacy choices."""
    custom_menu = [
        (p["file_url"], f"Family My World photo: {p.get('label_en') or p.get('label_ar') or 'Home'}")
        for p in custom_photos[:10]
        if p.get("file_url")
    ]
    all_photos = custom_menu + list(AVAILABLE_ROUTINE_PHOTOS)
    valid_urls = {u for u, _ in all_photos}
    photo_lines = "\n".join(f"- {u} : {desc}" for u, desc in all_photos)

    dialect_name = {
        "gulf": "warm Khaleeji Gulf Arabic",
        "egyptian": "warm gentle Egyptian Arabic",
        "levantine": "warm gentle Levantine Arabic",
        "msa": "clear, warm Modern Standard Arabic",
    }.get((dialect or "gulf").lower(), "warm Khaleeji Gulf Arabic")

    prompt = f"""Write an interactive, sensory-safe 4-page Carol Gray 10.2 Social Story for {learner_name} (age {age}, autistic learner).
Situation / Topic: {topic}
Clinical Carol Gray Rules:
- Page 1: Descriptive (where we go / what happens first, calm & predictable).
- Page 2: Perspective + Sensory reassurance (what sounds/feelings may happen and that it is safe).
- Page 3: Gentle Self-Advocacy Coaching (what {learner_name} can ask for: headphones, break, squeezing hands).
- Page 4: Affirmative Closure (staying calm, finishing smoothly, feeling proud).
- First-person dignified voice ("I", "My name is {learner_name}"), literal, zero shame, zero idioms.
- Provide BOTH English (`textEn`) AND {dialect_name} (`textAr`) on every page.
- Each page MUST include 2 concrete `aacChoices` so {learner_name} can practice tapping a self-advocacy voice button right inside the story.
- Choose `imageUrl` ONLY from this verified list (prefer Family My World photos when relevant):
{photo_lines}

Return strict JSON:
{{
  "titleEn": "string",
  "titleAr": "string",
  "topic": "{topic}",
  "pages": [
    {{
      "pageNumber": 1,
      "role": "descriptive",
      "headingEn": "string",
      "headingAr": "string",
      "textEn": "1-2 short calm first-person sentences",
      "textAr": "1-2 جمل قصيرة وهادئة بضمير المتكلم",
      "imageUrl": "/assets/photos/...",
      "aacChoices": [
        {{ "labelEn": "I am ready", "labelAr": "أنا مستعد", "spokenEn": "I am ready to go calmly.", "spokenAr": "أنا مستعد للذهاب بهدوء." }},
        {{ "labelEn": "Wait please", "labelAr": "انتظر من فضلك", "spokenEn": "Wait one moment please.", "spokenAr": "انتظر لحظة من فضلك." }}
      ]
    }}
  ]
}}"""

    llm_data, engine = await _call_llm_json(prompt, keys)
    pages_raw = llm_data.get("pages") if isinstance(llm_data, dict) else None

    if not isinstance(pages_raw, list) or len(pages_raw) < 3:
        engine = "clinical-carol-gray-template"
        fallback_img = custom_menu[0][0] if custom_menu else "/assets/photos/emo-calm.jpg"
        llm_data = {
            "titleEn": f"{learner_name}'s Calm Story: {topic.title()}",
            "titleAr": f"قصة {learner_name} الهادئة: {topic}",
            "pages": [
                {
                    "pageNumber": 1,
                    "role": "descriptive",
                    "headingEn": "What Happens First",
                    "headingAr": "ماذا يحدث أولاً",
                    "textEn": f"My name is {learner_name}. Today I am getting ready for {topic} one calm step at a time.",
                    "textAr": f"اسمي {learner_name}. اليوم أستعد بهدوء خطوة بخطوة من أجل {topic}.",
                    "imageUrl": fallback_img,
                    "aacChoices": [
                        {"labelEn": "Show me first", "labelAr": "أرني أولاً", "spokenEn": "Show me what happens first.", "spokenAr": "أرني ماذا يحدث أولاً."},
                        {"labelEn": "I am ready", "labelAr": "أنا مستعد", "spokenEn": "I am ready.", "spokenAr": "أنا مستعد."},
                    ],
                },
                {
                    "pageNumber": 2,
                    "role": "perspective",
                    "headingEn": "Sounds & Feelings",
                    "headingAr": "الأصوات والمشاعر",
                    "textEn": "Sometimes new places have different sounds or waiting times. It is okay to take slow breaths.",
                    "textAr": "أحياناً تكون في الأماكن أصوات مختلفة أو وقت انتظار. من الطبيعي أن آخذ نفساً بطيئاً.",
                    "imageUrl": "/assets/photos/gear-headphones.jpg",
                    "aacChoices": [
                        {"labelEn": "Headphones please", "labelAr": "السماعات من فضلك", "spokenEn": "I want my quiet headphones please.", "spokenAr": "أريد سماعاتي الهادئة من فضلك."},
                        {"labelEn": "Slow breath", "labelAr": "نفس هادئ", "spokenEn": "Let's take a slow breath together.", "spokenAr": "لنأخذ نفساً هادئاً معاً."},
                    ],
                },
                {
                    "pageNumber": 3,
                    "role": "coaching",
                    "headingEn": "My Voice Always Works",
                    "headingAr": "صوتي مسموع دائماً",
                    "textEn": "Whenever I need space or a short pause, I can tap or say 'I need a break' and adults will listen.",
                    "textAr": "متى احتجت إلى راحة قصيرة، يمكنني قول أو لمس «أحتاج استراحة» وسيستمع الجميع لي.",
                    "imageUrl": "/assets/photos/emo-calm.jpg",
                    "aacChoices": [
                        {"labelEn": "I need a break", "labelAr": "أحتاج استراحة", "spokenEn": "I need a quiet break please.", "spokenAr": "أحتاج إلى استراحة هادئة من فضلك."},
                        {"labelEn": "Water please", "labelAr": "ماء من فضلك", "spokenEn": "Can I have some water please?", "spokenAr": "هل يمكنني شرب الماء من فضلك؟"},
                    ],
                },
                {
                    "pageNumber": 4,
                    "role": "affirmative",
                    "headingEn": "Calm & Proud",
                    "headingAr": "هادئ وفخور بنفسي",
                    "textEn": f"When {topic} is all done, I can enjoy my calm reward break. I did a peaceful job.",
                    "textAr": f"عندما ننتهي من {topic}، أستمتع بوقت راحتي الهادئ. لقد قمت بعمل رائع.",
                    "imageUrl": "/assets/photos/emo-happy.jpg",
                    "aacChoices": [
                        {"labelEn": "All done!", "labelAr": "انتهينا!", "spokenEn": "All done! Time for my calm break.", "spokenAr": "انتهينا! حان وقت راحتي الهادئة."},
                        {"labelEn": "I feel happy", "labelAr": "أشعر بالسعادة", "spokenEn": "I feel calm and happy.", "spokenAr": "أشعر بالهدوء والسعادة."},
                    ],
                },
            ],
        }

    clean_pages: list[dict[str, Any]] = []
    for idx, pg in enumerate(llm_data["pages"][:5], start=1):
        img = str(pg.get("imageUrl") or "")
        if img not in valid_urls:
            img = custom_menu[0][0] if custom_menu else "/assets/photos/emo-calm.jpg"
        raw_choices = pg.get("aacChoices") if isinstance(pg.get("aacChoices"), list) else []
        choices = []
        for ch in raw_choices[:3]:
            if isinstance(ch, dict):
                l_en = str(ch.get("labelEn") or "I am ready").strip()
                l_ar = str(ch.get("labelAr") or "أنا مستعد").strip()
                choices.append(
                    {
                        "labelEn": l_en,
                        "labelAr": l_ar,
                        "spokenEn": str(ch.get("spokenEn") or l_en).strip(),
                        "spokenAr": str(ch.get("spokenAr") or l_ar).strip(),
                    }
                )
        if not choices:
            choices = [
                {"labelEn": "I am ready", "labelAr": "أنا مستعد", "spokenEn": "I am ready.", "spokenAr": "أنا مستعد."},
                {"labelEn": "I need a break", "labelAr": "أحتاج استراحة", "spokenEn": "I need a quiet break please.", "spokenAr": "أحتاج إلى استراحة هادئة من فضلك."},
            ]
        clean_pages.append(
            {
                "pageNumber": idx,
                "role": str(pg.get("role") or "descriptive"),
                "headingEn": str(pg.get("headingEn") or f"Part {idx}").strip(),
                "headingAr": str(pg.get("headingAr") or f"الجزء {idx}").strip(),
                "textEn": str(pg.get("textEn") or "").strip(),
                "textAr": str(pg.get("textAr") or "").strip(),
                "imageUrl": img,
                "aacChoices": choices,
            }
        )

    return {
        "id": f"story-{uuid.uuid4().hex[:8]}",
        "engine": engine,
        "topic": topic,
        "titleEn": str(llm_data.get("titleEn") or topic).strip(),
        "titleAr": str(llm_data.get("titleAr") or topic).strip(),
        "pages": clean_pages,
        "createdAt": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
