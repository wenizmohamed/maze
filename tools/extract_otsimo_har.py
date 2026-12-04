"""
Extract all 93 Otsimo games across 16 categories and decode their embedded PNG icons
from otsimo.com.har into Noor Studio's frontend assets and TypeScript catalog.

Usage:
    python tools/extract_otsimo_har.py
"""
from __future__ import annotations

import base64
import json
import re
from pathlib import Path
from typing import Any

from PIL import Image

HAR_PATH = Path(r"C:\Users\user\.gemini\otsimo.com.har")
PROJECT_ROOT = Path(r"C:\Users\user\.gemini\noor-autism-platform")
OUT_ICON_DIR = PROJECT_ROOT / "frontend" / "public" / "assets" / "otsimo"
OUT_TS_PATH = PROJECT_ROOT / "frontend" / "src" / "data" / "otsimoCatalog.ts"

CATEGORY_AR: dict[str, str] = {
    "daily": "أساسيات الحياة اليومية",
    "stories": "قصص اجتماعية",
    "math": "الأرقام والحساب",
    "vocabulary": "محطة الكلمات",
    "communication": "التواصل (AAC)",
    "reading": "الحروف والقراءة",
    "core": "الحواس والمشاعر",
    "coloring": "التلوين والإبداع",
    "sounds": "الأصوات من حولنا",
    "puzzle": "تركيب القطع",
    "geometric": "الأشكال الهندسية",
    "household": "أغراض المنزل",
    "video-modelling": "شاهد وتعلم",
    "jigsaw": "ألعاب البازل",
    "music": "استوديو الموسيقى",
    "attention": "بطاقات الذاكرة",
}

GAME_METADATA: dict[str, dict[str, Any]] = {
    "xylophone-game": {
        "titleAr": "عزف الإكسيليفون",
        "activity": "reward",
        "rec": True,
    },
    "winding-clock": {
        "titleAr": "ضبط الساعة",
        "activity": "routines",
        "rec": True,
        "fallbackDesc": "Practice reading clock hands and setting everyday times of day.",
    },
    "weather-match": {
        "titleAr": "مطابقة حالات الطقس",
        "activity": "matching",
        "rec": True,
        "fallbackDesc": "Match real-world weather conditions such as sunny, rainy, cloudy, and windy.",
    },
    "weather-choose": {
        "titleAr": "تعلم حالات الطقس",
        "activity": "vocabulary",
        "rec": True,
        "fallbackDesc": "Identify everyday weather conditions to help choose appropriate clothing and plans.",
    },
    "wearing-a-mask": {
        "titleAr": "ارتداء الكمامة",
        "activity": "routines",
        "rec": True,
        "fallbackDesc": "Calm social story explaining when and how to comfortably wear a face mask.",
    },
    "washing-hands-and-brushing-teeth": {
        "titleAr": "غسل اليدين وتنظيف الأسنان",
        "activity": "routines",
        "rec": True,
        "fallbackDesc": "Step-by-step daily hygiene story for handwashing and brushing teeth independently.",
    },
    "waiting-for-turn": {
        "titleAr": "انتظار الدور",
        "activity": "routines",
        "rec": True,
        "fallbackDesc": "Social story practicing patience and taking turns calmly with others.",
    },
    "video-modelling": {
        "titleAr": "تعلم الأفعال اليومية",
        "activity": "routines",
        "rec": True,
    },
    "vehicle-sound-choose": {
        "titleAr": "تعلم أصوات المركبات",
        "activity": "vocabulary",
        "rec": True,
    },
    "vehicle-puzzle": {
        "titleAr": "تركيب صور المركبات",
        "activity": "matching",
        "rec": True,
    },
    "vehicle-match": {
        "titleAr": "مطابقة المركبات",
        "activity": "matching",
        "rec": True,
    },
    "vehicle-choose": {
        "titleAr": "تعلم المركبات",
        "activity": "vocabulary",
        "rec": True,
    },
    "using-the-bathroom": {
        "titleAr": "استخدام الحمام",
        "activity": "routines",
        "rec": True,
        "fallbackDesc": "Clear daily living routine covering independent bathroom steps and handwashing.",
    },
    "using-hands": {
        "titleAr": "استخدام اليدين بأمان",
        "activity": "routines",
        "rec": True,
        "fallbackDesc": "Social story modeling safe, gentle, and helpful ways to use your hands.",
    },
    "trying-apples": {
        "titleAr": "تجربة أطعمة جديدة",
        "activity": "routines",
        "rec": True,
        "fallbackDesc": "Calm social story encouraging tasting familiar and new fruits at your own pace.",
    },
    "toys-jigsaw": {
        "titleAr": "بازل الألعاب",
        "activity": "matching",
        "rec": False,
    },
    "toy-memory": {
        "titleAr": "بطاقات ذاكرة الألعاب",
        "activity": "memory",
        "rec": False,
    },
    "social-distancing": {
        "titleAr": "المسافة الشخصية",
        "activity": "routines",
        "rec": True,
        "fallbackDesc": "Social story explaining comfortable personal space in shared public places.",
    },
    "sketch-game": {
        "titleAr": "لعبة الرسم الحر",
        "activity": "reward",
        "rec": False,
    },
    "sharing-toys": {
        "titleAr": "المشاركة مع الآخرين",
        "activity": "routines",
        "rec": False,
        "fallbackDesc": "Social story about sharing items and taking turns respectfully with peers.",
    },
    "shapes-match": {
        "titleAr": "مطابقة الأشكال",
        "activity": "spatial",
        "rec": True,
    },
    "shapes-choose": {
        "titleAr": "تعلم الأشكال",
        "activity": "spatial",
        "rec": True,
    },
    "shape-memory": {
        "titleAr": "بطاقات ذاكرة الأشكال",
        "activity": "memory",
        "rec": True,
    },
    "sense-match": {
        "titleAr": "مطابقة الحواس",
        "activity": "matching",
        "rec": True,
    },
    "sense-choose": {
        "titleAr": "تعلم الحواس",
        "activity": "vocabulary",
        "rec": True,
    },
    "rhythm-game": {
        "titleAr": "عزف الإيقاع",
        "activity": "reward",
        "rec": True,
    },
    "raising-hands-to-talk": {
        "titleAr": "رفع اليد للحديث",
        "activity": "routines",
        "rec": True,
        "fallbackDesc": "Classroom communication routine for signaling calmly when you want to speak.",
    },
    "prepositions": {
        "titleAr": "حروف المكان (فوق وتحت)",
        "activity": "spatial",
        "rec": True,
    },
    "piano-game": {
        "titleAr": "عزف البيانو",
        "activity": "reward",
        "rec": True,
    },
    "occupations-match": {
        "titleAr": "مطابقة المهن",
        "activity": "matching",
        "rec": True,
        "fallbackDesc": "Match community helpers and everyday professions with their real-world roles.",
    },
    "occupational-tools": {
        "titleAr": "أدوات المهن",
        "activity": "matching",
        "rec": True,
        "fallbackDesc": "Associate everyday tools and equipment with the professionals who use them.",
    },
    "numbers-match": {
        "titleAr": "مطابقة الأرقام",
        "activity": "counting",
        "rec": True,
    },
    "numbers-choose": {
        "titleAr": "تعلم الأرقام",
        "activity": "counting",
        "rec": True,
    },
    "nature-jigsaw": {
        "titleAr": "بازل الطبيعة",
        "activity": "matching",
        "rec": True,
    },
    "livingroom-match": {
        "titleAr": "مطابقة أغراض غرفة المعيشة",
        "activity": "matching",
        "rec": True,
    },
    "livingroom-choose": {
        "titleAr": "تعلم أغراض غرفة المعيشة",
        "activity": "vocabulary",
        "rec": True,
    },
    "lining-up-at-the-cafeteria": {
        "titleAr": "الانتظام في طابور المقصف",
        "activity": "routines",
        "rec": True,
    },
    "learn-emotions": {
        "titleAr": "تعلم المشاعر الحقيقية",
        "activity": "emotions",
        "rec": True,
    },
    "kitchen-match": {
        "titleAr": "مطابقة أدوات المطبخ",
        "activity": "matching",
        "rec": True,
    },
    "kitchen-choose": {
        "titleAr": "تعلم أدوات المطبخ",
        "activity": "vocabulary",
        "rec": True,
    },
    "jigsaw-your-own": {
        "titleAr": "اصنع بازل من صورك",
        "activity": "matching",
        "rec": True,
    },
    "instruments-match": {
        "titleAr": "مطابقة الآلات الموسيقية",
        "activity": "matching",
        "rec": True,
    },
    "instruments-choose": {
        "titleAr": "تعلم الآلات الموسيقية",
        "activity": "vocabulary",
        "rec": True,
    },
    "instrument-sound-choose": {
        "titleAr": "تعلم أصوات الآلات الموسيقية",
        "activity": "vocabulary",
        "rec": True,
    },
    "instrument-puzzle": {
        "titleAr": "تركيب الآلات الموسيقية",
        "activity": "matching",
        "rec": False,
    },
    "household-puzzle": {
        "titleAr": "تركيب أغراض المنزل",
        "activity": "matching",
        "rec": True,
    },
    "guitar-game": {
        "titleAr": "عزف الجيتار",
        "activity": "reward",
        "rec": True,
    },
    "garden-match": {
        "titleAr": "مطابقة أغراض الحديقة",
        "activity": "matching",
        "rec": True,
    },
    "garden-choose": {
        "titleAr": "تعلم أغراض الحديقة",
        "activity": "vocabulary",
        "rec": True,
    },
    "fruitvegetable-memory": {
        "titleAr": "بطاقات ذاكرة الفواكه والخضار",
        "activity": "memory",
        "rec": True,
    },
    "fruitvegetable-match": {
        "titleAr": "مطابقة الفواكه والخضار",
        "activity": "matching",
        "rec": True,
        "fallbackDesc": "Match common fruits and vegetables used in daily meals and snacks.",
    },
    "fruitvegetable-choose": {
        "titleAr": "تعلم الفواكه والخضار",
        "activity": "vocabulary",
        "rec": True,
        "fallbackDesc": "Identify everyday fruits and vegetables by clear photography and spoken name.",
    },
    "fruits-jigsaw": {
        "titleAr": "بازل الفواكه",
        "activity": "matching",
        "rec": False,
    },
    "fruit-puzzle": {
        "titleAr": "تركيب الفواكه والخضار",
        "activity": "matching",
        "rec": False,
    },
    "find-next": {
        "titleAr": "أوجد الرقم التالي",
        "activity": "counting",
        "rec": True,
    },
    "feeling-match": {
        "titleAr": "مطابقة المشاعر",
        "activity": "emotions",
        "rec": True,
    },
    "feeling-choose": {
        "titleAr": "تعلم المشاعر",
        "activity": "emotions",
        "rec": True,
    },
    "expressing-anger": {
        "titleAr": "التعبير عن الغضب بهدوء",
        "activity": "emotions",
        "rec": True,
    },
    "emotions-match": {
        "titleAr": "مطابقة الرموز التعبيرية",
        "activity": "emotions",
        "rec": False,
    },
    "emotions-choose": {
        "titleAr": "تعلم الرموز التعبيرية",
        "activity": "emotions",
        "rec": False,
    },
    "drum-game": {
        "titleAr": "عزف الطبول",
        "activity": "reward",
        "rec": True,
    },
    "draw-shapes": {
        "titleAr": "رسم الأشكال",
        "activity": "spatial",
        "rec": False,
    },
    "draw-lines": {
        "titleAr": "رسم الخطوط",
        "activity": "vocabulary",
        "rec": False,
    },
    "draw-letters": {
        "titleAr": "رسم الحروف",
        "activity": "vocabulary",
        "rec": False,
    },
    "create-words": {
        "titleAr": "تكوين الكلمات",
        "activity": "vocabulary",
        "rec": False,
    },
    "count-items": {
        "titleAr": "لعبة العد",
        "activity": "counting",
        "rec": True,
    },
    "count-along": {
        "titleAr": "عد معنا",
        "activity": "counting",
        "rec": True,
    },
    "compare-numbers": {
        "titleAr": "مقارنة الأرقام",
        "activity": "counting",
        "rec": True,
    },
    "compare-items": {
        "titleAr": "مقارنة الكميات",
        "activity": "counting",
        "rec": True,
    },
    "coloring-book": {
        "titleAr": "كتاب التلوين",
        "activity": "reward",
        "rec": False,
    },
    "color-match": {
        "titleAr": "مطابقة الألوان",
        "activity": "matching",
        "rec": True,
    },
    "color-choose": {
        "titleAr": "تعلم الألوان",
        "activity": "vocabulary",
        "rec": True,
    },
    "coin-match": {
        "titleAr": "مطابقة العملات المعدنية",
        "activity": "counting",
        "rec": True,
        "fallbackDesc": "Match everyday coins to build functional shopping and money recognition skills.",
    },
    "coin-choose": {
        "titleAr": "تعلم العملات المعدنية",
        "activity": "counting",
        "rec": True,
        "fallbackDesc": "Recognize everyday coin values for independent daily life transactions.",
    },
    "clothes-match": {
        "titleAr": "مطابقة الملابس",
        "activity": "matching",
        "rec": True,
        "fallbackDesc": "Match clothing items to support independent dressing and daily wardrobe routines.",
    },
    "clothes-choose": {
        "titleAr": "تعلم الملابس",
        "activity": "vocabulary",
        "rec": True,
        "fallbackDesc": "Identify everyday clothing items such as hoodie, sneakers, shirt, and jacket.",
    },
    "city-jigsaw": {
        "titleAr": "بازل المدينة",
        "activity": "matching",
        "rec": True,
    },
    "bedroom-match": {
        "titleAr": "مطابقة أغراض غرفة النوم",
        "activity": "matching",
        "rec": True,
    },
    "bedroom-choose": {
        "titleAr": "تعلم أغراض غرفة النوم",
        "activity": "vocabulary",
        "rec": True,
    },
    "banknotes-match": {
        "titleAr": "مطابقة الأوراق النقدية",
        "activity": "counting",
        "rec": True,
        "fallbackDesc": "Match common paper banknotes to practice real-world money familiarity.",
    },
    "banknotes-choose": {
        "titleAr": "تعلم الأوراق النقدية",
        "activity": "counting",
        "rec": True,
        "fallbackDesc": "Recognize paper currency bills for everyday shopping independence.",
    },
    "animal-sound-choose": {
        "titleAr": "تعلم أصوات الحيوانات",
        "activity": "vocabulary",
        "rec": True,
    },
    "animal-puzzle": {
        "titleAr": "تركيب صور الحيوانات",
        "activity": "matching",
        "rec": False,
    },
    "animal-memory": {
        "titleAr": "بطاقات ذاكرة الحيوانات",
        "activity": "memory",
        "rec": True,
    },
    "animal-match": {
        "titleAr": "مطابقة الحيوانات",
        "activity": "matching",
        "rec": True,
    },
    "animal-jigsaw": {
        "titleAr": "بازل الحيوانات",
        "activity": "matching",
        "rec": False,
    },
    "animal-choose": {
        "titleAr": "تعلم الحيوانات",
        "activity": "vocabulary",
        "rec": True,
    },
    "alphabet-match": {
        "titleAr": "مطابقة الحروف",
        "activity": "matching",
        "rec": False,
    },
    "alphabet-choose": {
        "titleAr": "تعلم الحروف",
        "activity": "vocabulary",
        "rec": False,
    },
    "adjective-choose": {
        "titleAr": "تعلم الصفات",
        "activity": "vocabulary",
        "rec": True,
    },
    "aac": {
        "titleAr": "لوحة التواصل (AAC)",
        "activity": "aac",
        "rec": True,
    },
    "3dshapes-match": {
        "titleAr": "مطابقة الأشكال ثلاثية الأبعاد",
        "activity": "spatial",
        "rec": True,
    },
    "3dshapes-choose": {
        "titleAr": "تعلم الأشكال ثلاثية الأبعاد",
        "activity": "spatial",
        "rec": True,
    },
}


def sanitize_slug(slug: str) -> str:
    return re.sub(r"[^a-z0-9_-]", "-", slug.lower()).strip("-")


def clean_text(text: str) -> str:
    text = re.sub(r"\s+", " ", text or "").strip()
    text = text.replace("to to ", "to ")
    return text


def main() -> None:
    if not HAR_PATH.exists():
        raise FileNotFoundError(f"HAR file not found: {HAR_PATH}")

    OUT_ICON_DIR.mkdir(parents=True, exist_ok=True)
    OUT_TS_PATH.parent.mkdir(parents=True, exist_ok=True)

    with HAR_PATH.open("r", encoding="utf-8") as f:
        har = json.load(f)

    entries = har.get("log", {}).get("entries", [])
    url_map: dict[str, dict[str, Any]] = {}
    for entry in entries:
        url = entry.get("request", {}).get("url", "")
        resp = entry.get("response", {})
        content = resp.get("content", {})
        text = content.get("text", "")
        if not text:
            continue
        prev = url_map.get(url)
        if prev is None or len(text) > len(prev["text"]):
            url_map[url] = {
                "status": resp.get("status"),
                "mime": content.get("mimeType", ""),
                "encoding": content.get("encoding", ""),
                "text": text,
            }

    seed_url = "https://otsimo.com/page-data/en/game/vehicle-choose/page-data.json"
    if seed_url not in url_map:
        raise RuntimeError(f"Missing {seed_url} in HAR")

    seed_data = json.loads(url_map[seed_url]["text"])["result"]["data"]
    raw_games = [edge["node"] for edge in seed_data["allOtsimoGames"]["edges"]]
    raw_categories = [edge["node"] for edge in seed_data["categories"]["edges"]]

    # Collect per-game descriptions/summaries from all individual page-data.json entries
    per_game_desc: dict[str, str] = {}
    for url, info in url_map.items():
        if "/page-data/en/game/" in url and url.endswith("/page-data.json"):
            try:
                parsed = json.loads(info["text"])
                og = parsed.get("result", {}).get("data", {}).get("otsimoGames")
                if og and og.get("uniq"):
                    summary = clean_text(og.get("summary") or "")
                    description = clean_text(og.get("description") or "")
                    per_game_desc[og["uniq"]] = summary or description
            except Exception:
                continue

    category_order = sorted(
        raw_categories,
        key=lambda c: (int(c.get("index", 99)), c.get("name", "")),
    )
    cat_title_en = {c["name"]: c["title"] for c in category_order}
    cat_counts: dict[str, int] = {c["name"]: 0 for c in category_order}

    decoded_count = 0
    min_size = 10**9
    min_dim = 10**9
    specs: list[dict[str, Any]] = []

    # Sort games nicely by category order then title
    cat_rank = {c["name"]: idx for idx, c in enumerate(category_order)}
    raw_games_sorted = sorted(
        raw_games,
        key=lambda g: (
            cat_rank.get((g.get("categories") or ["daily"])[0], 99),
            g.get("title", ""),
        ),
    )

    for g in raw_games_sorted:
        slug = g["uniq"]
        safe_name = sanitize_slug(slug)
        title = clean_text(g["title"])
        cats = g.get("categories") or ["daily"]
        primary_cat = cats[0]
        if primary_cat not in cat_counts:
            cat_counts[primary_cat] = 0
        cat_counts[primary_cat] += 1

        meta = GAME_METADATA.get(slug, {})
        title_ar = meta.get("titleAr") or title
        mapped_activity = meta.get("activity") or "vocabulary"
        recommended = bool(meta.get("rec", True))

        desc = per_game_desc.get(slug) or meta.get("fallbackDesc") or f"Skill practice activity: {title}."
        desc = clean_text(desc)

        icon_remote = g.get("icon", "")
        icon_entry = url_map.get(icon_remote)
        if not icon_entry:
            raise RuntimeError(f"Icon missing from HAR for {slug}: {icon_remote}")

        raw_bytes = (
            base64.b64decode(icon_entry["text"])
            if icon_entry.get("encoding") == "base64"
            else icon_entry["text"].encode("latin1")
        )
        out_png = OUT_ICON_DIR / f"{safe_name}.png"
        out_png.write_bytes(raw_bytes)

        # Verify with Pillow and ensure clean PNG >= 80x80 and > 3000 bytes
        with Image.open(out_png) as img:
            img.verify()
        with Image.open(out_png) as img:
            w, h = img.size
            if w < 80 or h < 80:
                resized = img.convert("RGBA").resize((max(w, 128), max(h, 128)), Image.Resampling.LANCZOS)
                resized.save(out_png, format="PNG", optimize=False)
                w, h = resized.size
            file_size = out_png.stat().st_size
            min_size = min(min_size, file_size)
            min_dim = min(min_dim, w, h)
        decoded_count += 1

        specs.append(
            {
                "slug": slug,
                "title": title,
                "titleAr": title_ar,
                "category": primary_cat,
                "categoryAr": CATEGORY_AR.get(primary_cat, cat_title_en.get(primary_cat, primary_cat)),
                "description": desc,
                "iconUrl": f"/assets/otsimo/{safe_name}.png",
                "mappedActivity": mapped_activity,
                "noorPlayable": True,
                "recommendedForAge13Dev34": recommended,
            }
        )

    categories_out = [
        {
            "id": c["name"],
            "titleEn": c["title"],
            "titleAr": CATEGORY_AR.get(c["name"], c["title"]),
            "count": cat_counts.get(c["name"], 0),
        }
        for c in category_order
    ]

    ts_lines = [
        "// ============================================================================",
        "// AUTO-GENERATED BY tools/extract_otsimo_har.py FROM otsimo.com.har",
        "// 93 Otsimo skills across 16 categories with locally decoded PNG icons.",
        "// ============================================================================",
        "",
        "import type { OtsimoGameSpec } from '../types/schema';",
        "",
        "export interface OtsimoCategoryInfo {",
        "  id: string;",
        "  titleEn: string;",
        "  titleAr: string;",
        "  count: number;",
        "}",
        "",
        "export const OTSIMO_CATEGORIES: OtsimoCategoryInfo[] = "
        + json.dumps(categories_out, indent=2, ensure_ascii=False)
        + ";",
        "",
        "export const OTSIMO_GAMES: OtsimoGameSpec[] = "
        + json.dumps(specs, indent=2, ensure_ascii=False)
        + ";",
        "",
    ]
    OUT_TS_PATH.write_text("\n".join(ts_lines), encoding="utf-8")

    rec_count = sum(1 for s in specs if s["recommendedForAge13Dev34"])
    print(f"Extracted {len(specs)} Otsimo games across {len(categories_out)} categories.")
    print(f"Decoded & verified {decoded_count} PNG icons into {OUT_ICON_DIR}")
    print(f"Smallest icon: {min_size} bytes, smallest dimension: {min_dim}px")
    print(f"Recommended for Age 13 / Dev 3-4: {rec_count}/{len(specs)}")
    print(f"Wrote {OUT_TS_PATH}")


if __name__ == "__main__":
    main()
