"""FastAPI backend for Noor Studio (ABA telemetry, sensory profiles, media, reports)."""

from __future__ import annotations

import base64
import csv
import hashlib
import hmac
import html
import io
import json
import os
import re
import secrets
import sqlite3
import uuid
import zlib
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, File, Form, Header, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from db import (
    MASTERY_DOMAINS,
    PROMPT_LEVEL_META,
    VALID_ACTIVITY_IDS,
    VALID_DOMAINS,
    VB_MAPP_DOMAIN_MAP,
    db_session,
    get_api_settings_map,
    get_profile_row,
    get_uploads_dir,
    hash_pin,
    init_db,
    normalize_sensory_profile,
    row_to_media,
    row_to_profile,
    row_to_routine,
    row_to_session,
    row_to_trial,
    upsert_api_settings,
    utc_now_iso,
    verify_pin_hash,
)
from seed import seed_if_empty
from tts_engine import (
    VOICE_CATALOG,
    create_elevenlabs_custom_voice,
    create_grok_custom_voice,
    create_grok_realtime_session,
    delete_elevenlabs_custom_voice,
    is_elevenlabs_key_id,
    is_valid_elevenlabs_key,
    list_grok_custom_voices,
    synthesize_speech,
)
from ai_engine import (
    evaluate_child_speech,
    generate_clinical_insights,
    generate_custom_routine,
    generate_social_story,
    mask_secret,
    resolve_provider_keys,
    test_provider_connection,
)

MAX_UPLOAD_BYTES = 50 * 1024 * 1024  # 50 MB for parent video modeling uploads

ALLOWED_EXTENSIONS: dict[str, str] = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".webp": "image/webp",
    ".gif": "image/gif",
    ".mp4": "video/mp4",
    ".webm": "video/webm",
    ".mov": "video/quicktime",
    ".m4v": "video/x-m4v",
    ".mp3": "audio/mpeg",
    ".wav": "audio/wav",
    ".ogg": "audio/ogg",
    ".m4a": "audio/mp4",
    ".aac": "audio/aac",
}

MIME_TO_EXT: dict[str, str] = {
    "image/jpeg": ".jpg",
    "image/jpg": ".jpg",
    "image/png": ".png",
    "image/webp": ".webp",
    "image/gif": ".gif",
    "video/mp4": ".mp4",
    "video/webm": ".webm",
    "video/quicktime": ".mov",
    "video/x-m4v": ".m4v",
    "audio/mpeg": ".mp3",
    "audio/mp3": ".mp3",
    "audio/wav": ".wav",
    "audio/x-wav": ".wav",
    "audio/ogg": ".ogg",
    "audio/mp4": ".m4a",
    "audio/aac": ".aac",
}

VALID_MEDIA_KINDS = frozenset({"photo", "video", "audio"})
VALID_MEDIA_CATEGORIES = frozenset({"my_world", "vocabulary", "aac", "routines", "reward"})


# ---------------------------------------------------------------------------
# Request Schemas
# ---------------------------------------------------------------------------


class ProfileCreateRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=120)
    age: int = Field(..., ge=1, le=99)
    developmental_note: str = Field(default="", max_length=1000)
    avatar_url: str | None = Field(default=None, max_length=500)
    pin: str | None = Field(default=None, max_length=32)
    sensory_profile: dict[str, Any] | None = None


class ProfilePatchRequest(BaseModel):
    name: str | None = Field(default=None, min_length=1, max_length=120)
    age: int | None = Field(default=None, ge=1, le=99)
    developmental_note: str | None = Field(default=None, max_length=1000)
    avatar_url: str | None = Field(default=None, max_length=500)
    pin: str | None = Field(default=None, max_length=32)
    sensory_profile: dict[str, Any] | None = None


class VerifyPinRequest(BaseModel):
    pin: str = Field(..., min_length=1, max_length=32)


class SessionUpsertRequest(BaseModel):
    id: str | None = None
    profile_id: str
    activity: str
    started_at: str | None = None
    ended_at: str | None = None
    trials_count: int = Field(default=0, ge=0)
    independent_count: int = Field(default=0, ge=0)
    stars_earned: int = Field(default=0, ge=0)
    completed: bool = False


class TrialInput(BaseModel):
    client_trial_id: str = Field(..., min_length=1, max_length=200)
    profile_id: str
    session_id: str = Field(default="", max_length=200)
    activity: str
    domain: str
    target_id: str = Field(..., max_length=200)
    target_label: str = Field(..., max_length=300)
    distractor_ids: list[str] = Field(default_factory=list)
    choice_count: int = Field(default=2, ge=0, le=200)
    first_try_correct: bool = False
    completed: bool = True
    prompt_level: int = Field(default=0, ge=0, le=3)
    wrong_attempts: int = Field(default=0, ge=0)
    latency_ms: int = Field(default=0, ge=0)
    language: Literal["en", "ar"] = "en"
    created_at: str | None = None
    synced: bool | None = None


class TrialSyncRequest(BaseModel):
    trials: list[TrialInput] = Field(default_factory=list)


class ShareCreateRequest(BaseModel):
    profile_id: str
    note: str = Field(default="", max_length=1000)
    expires_days: int = Field(default=14, ge=1, le=365)
    snapshot_profile: dict[str, Any] | None = None
    snapshot_analytics: dict[str, Any] | None = None


class TtsRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=300)
    lang: Literal["en", "ar"] = "en"
    rate: float = Field(default=0.9, ge=0.55, le=1.25)
    voice_en: str | None = None
    voice_ar: str | None = None
    dialect: Literal["msa", "gulf", "egyptian", "levantine"] | None = None
    provider: Literal["gemini", "grok", "elevenlabs", "openai", "neural_free"] = "grok"


class ProviderSettingsUpdateRequest(BaseModel):
    gemini_api_key: str | None = None
    elevenlabs_api_key: str | None = None
    elevenlabs_voice_id: str | None = None
    grok_api_key: str | None = None
    grok_voice_id: str | None = None
    openai_api_key: str | None = None


class ProviderTestRequest(BaseModel):
    provider: Literal["gemini", "grok", "elevenlabs", "openai", "neural_free"] = "grok"
    lang: Literal["en", "ar"] = "en"


class RealtimeSessionRequest(BaseModel):
    profile_id: str | None = None
    learner_name: str = Field(default="Mazin", max_length=80)
    age: int = Field(default=13, ge=2, le=60)
    lang: Literal["en", "ar"] = "en"
    dialect: Literal["msa", "gulf", "egyptian", "levantine"] = "gulf"
    voice_id: str = Field(default="eve", max_length=64)
    mode: Literal["free", "greetings", "feelings", "transitions"] = "free"


class GenerateStoryRequest(BaseModel):
    profile_id: str | None = None
    learner_name: str = Field(default="Mazin", max_length=80)
    age: int = Field(default=13, ge=2, le=60)
    topic: str = Field(..., min_length=2, max_length=200)
    language: Literal["en", "ar"] = "en"
    dialect: Literal["msa", "gulf", "egyptian", "levantine"] = "gulf"
    custom_photos: list[dict[str, str]] = Field(default_factory=list)


class GenerateRoutineRequest(BaseModel):
    profile_id: str
    topic: str = Field(..., min_length=2, max_length=180)
    age: int = Field(default=13, ge=2, le=60)
    language: Literal["en", "ar"] = "en"


class ClinicalInsightsRequest(BaseModel):
    profile_id: str
    language: Literal["en", "ar"] = "en"


class RoutineStepOverrideRequest(BaseModel):
    profile_id: str
    pack_id: str = Field(..., min_length=1, max_length=160)
    step_id: str = Field(..., min_length=1, max_length=160)
    image_url: str = Field(default="", max_length=1000)
    video_url: str = Field(default="", max_length=1000)
    note: str = Field(default="", max_length=300)


class CommunityStarCloneRequest(BaseModel):
    profile_id: str


class CommunityPublishRequest(BaseModel):
    profile_id: str | None = None
    author_name: str = Field(default="Maze Family Contributor", max_length=120)
    audience: Literal["child", "teen", "senior_dignity"] = "child"
    vb_mapp_tag: str = Field(default="ADL Lvl 1-2", max_length=80)
    title_en: str = Field(..., min_length=2, max_length=160)
    title_ar: str = Field(default="", max_length=160)
    description_en: str = Field(default="", max_length=500)
    description_ar: str = Field(default="", max_length=500)
    cover_image_url: str = Field(default="/assets/photos/place-home.jpg", max_length=1000)
    video_url: str = Field(default="", max_length=1000)
    steps: list[dict[str, Any]] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _slugify(value: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9]+", "-", value.strip().lower()).strip("-")
    return cleaned or "learner"


def _parse_iso_utc(ts: str) -> datetime | None:
    if not ts:
        return None
    try:
        normalized = ts[:-1] + "+00:00" if ts.endswith("Z") else ts
        dt = datetime.fromisoformat(normalized)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except ValueError:
        return None


OPEN_ENDED_ACTIVITIES = frozenset(
    {"aac", "routines", "calm_corner", "reward", "voice_companion", "social_stories"}
)


def _is_independent(row: sqlite3.Row) -> bool:
    return bool(row["first_try_correct"]) and int(row["prompt_level"]) == 0


def _is_discrete_trial(row: sqlite3.Row) -> bool:
    return str(row["activity"]) not in OPEN_ENDED_ACTIVITIES


def compute_analytics(conn: sqlite3.Connection, profile_id: str) -> dict[str, Any]:
    """Compute the exact AnalyticsSummary contract for a learner profile.

    Clinical BCBA fix: `independence_rate` is calculated strictly from discrete
    receptive/cognitive trials (`activity not in ('aac', 'routines', 'calm_corner', 'reward')`)
    so open-ended AAC taps and Routine step checkoffs never artificially inflate
    receptive/cognitive independence KPIs.
    """
    profile_row = get_profile_row(conn, profile_id)
    if profile_row is None:
        raise HTTPException(status_code=404, detail="Profile not found")

    session_rows = conn.execute(
        "SELECT * FROM sessions WHERE profile_id = ? ORDER BY started_at DESC",
        (profile_id,),
    ).fetchall()

    trial_rows = conn.execute(
        "SELECT * FROM trials WHERE profile_id = ? ORDER BY created_at DESC, id DESC",
        (profile_id,),
    ).fetchall()

    total_sessions = len(session_rows)
    total_trials = len(trial_rows)
    independent_trials = sum(1 for r in trial_rows if _is_independent(r))
    discrete_rows = [r for r in trial_rows if _is_discrete_trial(r)]
    discrete_trials = len(discrete_rows)
    discrete_independent_trials = sum(1 for r in discrete_rows if _is_independent(r))
    independence_rate = (
        round((discrete_independent_trials / discrete_trials) * 100.0, 1)
        if discrete_trials > 0
        else 0.0
    )
    avg_latency_ms = (
        int(round(sum(int(r["latency_ms"]) for r in trial_rows) / total_trials))
        if total_trials > 0
        else 0
    )

    today_date = datetime.now(timezone.utc).date()
    today_iso = today_date.isoformat()

    # Streak across consecutive calendar days with any trial or completed session
    active_dates: set[str] = set()
    for r in trial_rows:
        date_part = (r["created_at"] or "")[:10]
        if len(date_part) == 10:
            active_dates.add(date_part)
    for s in session_rows:
        if bool(s["completed"]):
            date_part = (s["started_at"] or "")[:10]
            if len(date_part) == 10:
                active_dates.add(date_part)

    streak = 0
    if today_iso in active_dates:
        cursor = today_date
    elif (today_date - timedelta(days=1)).isoformat() in active_dates:
        cursor = today_date - timedelta(days=1)
    else:
        cursor = None

    while cursor is not None and cursor.isoformat() in active_dates:
        streak += 1
        cursor -= timedelta(days=1)

    # Today's completed activities (deduplicated in chronological completion order)
    today_completed: list[str] = []
    seen_activities: set[str] = set()
    for s in reversed(session_rows):
        if not bool(s["completed"]):
            continue
        start_day = (s["started_at"] or "")[:10]
        end_day = (s["ended_at"] or "")[:10]
        if start_day == today_iso or end_day == today_iso:
            act = s["activity"]
            if act in VALID_ACTIVITY_IDS and act not in seen_activities:
                seen_activities.add(act)
                today_completed.append(act)

    # Prompt hierarchy breakdown (always 4 levels: 0, 1, 2, 3)
    prompt_counts: dict[int, int] = {0: 0, 1: 0, 2: 0, 3: 0}
    for r in trial_rows:
        lvl = int(r["prompt_level"])
        if lvl in prompt_counts:
            prompt_counts[lvl] += 1

    prompt_breakdown = [
        {
            "level": level,
            "label": label_en,
            "labelAr": label_ar,
            "count": prompt_counts[level],
            "pct": round((prompt_counts[level] / total_trials) * 100.0, 1) if total_trials > 0 else 0.0,
        }
        for level, label_en, label_ar in PROMPT_LEVEL_META
    ]

    # Daily trend for last 14 calendar days (oldest -> newest)
    trials_by_date: dict[str, list[sqlite3.Row]] = {}
    for r in trial_rows:
        day_key = (r["created_at"] or "")[:10]
        if len(day_key) == 10:
            trials_by_date.setdefault(day_key, []).append(r)

    daily_trend: list[dict[str, Any]] = []
    for offset in range(13, -1, -1):
        day_str = (today_date - timedelta(days=offset)).isoformat()
        day_rows = trials_by_date.get(day_str, [])
        day_count = len(day_rows)
        if day_count > 0:
            day_indep = sum(1 for r in day_rows if _is_independent(r))
            day_rate = round((day_indep / day_count) * 100.0, 1)
            day_lat = int(round(sum(int(r["latency_ms"]) for r in day_rows) / day_count))
        else:
            day_rate = 0.0
            day_lat = 0
        daily_trend.append(
            {
                "date": day_str,
                "trials": day_count,
                "independence_rate": day_rate,
                "avg_latency_ms": day_lat,
            }
        )

    # Domain mastery across ALL 10 domains
    trials_by_domain: dict[str, list[sqlite3.Row]] = {}
    for r in trial_rows:
        trials_by_domain.setdefault(r["domain"], []).append(r)

    domain_mastery: list[dict[str, Any]] = []
    for domain_key, label_en, label_ar in MASTERY_DOMAINS:
        d_rows = trials_by_domain.get(domain_key, [])
        d_count = len(d_rows)
        d_indep = sum(1 for r in d_rows if _is_independent(r))
        d_rate = round((d_indep / d_count) * 100.0, 1) if d_count > 0 else 0.0
        d_lat = int(round(sum(int(r["latency_ms"]) for r in d_rows) / d_count)) if d_count > 0 else 0

        if d_count >= 5 and d_rate >= 80.0:
            status = "mastered"
        elif d_count >= 1 and d_rate >= 50.0:
            status = "emerging"
        elif d_count >= 1:
            status = "building"
        else:
            status = "not_started"

        vb_en, vb_ar, vb_lvl = VB_MAPP_DOMAIN_MAP.get(
            domain_key, ("VB-MAPP Functional Skill", "VB-MAPP مهارة وظيفية", "Lvl 1-3")
        )
        domain_mastery.append(
            {
                "domain": domain_key,
                "labelEn": label_en,
                "labelAr": label_ar,
                "vbMappDomain": vb_en,
                "vbMappDomainAr": vb_ar,
                "vbMappLevel": vb_lvl,
                "trials": d_count,
                "independent": d_indep,
                "independence_rate": d_rate,
                "avg_latency_ms": d_lat,
                "status": status,
            }
        )

    recent_trials = [row_to_trial(r) for r in trial_rows[:40]]

    return {
        "profile_id": profile_id,
        "total_sessions": total_sessions,
        "total_trials": total_trials,
        "independent_trials": independent_trials,
        "discrete_trials": discrete_trials,
        "discrete_independent_trials": discrete_independent_trials,
        "independence_rate": independence_rate,
        "avg_latency_ms": avg_latency_ms,
        "current_streak_days": streak,
        "today_completed_activities": today_completed,
        "prompt_breakdown": prompt_breakdown,
        "daily_trend": daily_trend,
        "domain_mastery": domain_mastery,
        "recent_trials": recent_trials,
    }


def _render_clinical_html(
    profile: dict[str, Any],
    analytics: dict[str, Any],
    lang: Literal["en", "ar"],
) -> str:
    """Render a calm, print-safe MotionSites-editorial BCBA clinical progress report."""
    is_ar = lang == "ar"
    direction = "rtl" if is_ar else "ltr"
    esc = html.escape
    generated_date = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    sp = profile["sensory_profile"]

    status_labels = {
        "mastered": ("متقن" if is_ar else "Mastered", "#EAF3ED", "#2E5E42"),
        "emerging": ("ناشئ" if is_ar else "Emerging", "#EBF3F4", "#2E5B61"),
        "building": ("قيد البناء" if is_ar else "Building", "#FAF2E4", "#8A5A19"),
        "not_started": ("لم يبدأ" if is_ar else "Not Started", "#F2EFE9", "#5C645E"),
    }

    prompt_labels_map = {
        0: "مستقل" if is_ar else "Independent",
        1: "تلميح بصري خفيف" if is_ar else "Visual Dim",
        2: "توجيه مرئي" if is_ar else "Guided Cue",
        3: "توجيه كامل" if is_ar else "Full Guided",
    }

    domain_lookup = {d["domain"]: (d["labelAr"] if is_ar else d["labelEn"]) for d in analytics["domain_mastery"]}

    # Build 12-domain table rows with VB-MAPP milestone alignment
    domain_rows_html: list[str] = []
    for item in analytics["domain_mastery"]:
        d_label = item["labelAr"] if is_ar else item["labelEn"]
        vb_label = item.get("vbMappDomainAr") if is_ar else item.get("vbMappDomain")
        vb_lvl = item.get("vbMappLevel", "Lvl 1-3")
        st_label, st_bg, st_fg = status_labels[item["status"]]
        bar_color = "#5E8C71" if item["status"] == "mastered" else ("#4A7C82" if item["status"] == "emerging" else "#D4943A")
        rate_val = item["independence_rate"]
        lat_str = f"{item['avg_latency_ms']} ms" if item["trials"] > 0 else "-"
        domain_rows_html.append(
            f"""
            <tr>
              <td>
                <div class="cell-strong">{esc(d_label)}</div>
                <div style="font-size:11px;color:#4E5852;margin-top:2px;">{esc(str(vb_label or 'VB-MAPP'))} · <strong>{esc(str(vb_lvl))}</strong></div>
              </td>
              <td class="num">{item['trials']}</td>
              <td class="num">{item['independent']}</td>
              <td class="bar-cell">
                <div class="bar-wrap">
                  <div class="bar-track"><div class="bar-fill" style="width:{min(100.0, max(0.0, rate_val)):.1f}%;background:{bar_color};"></div></div>
                  <span class="num">{rate_val:.1f}%</span>
                </div>
              </td>
              <td class="num">{esc(lat_str)}</td>
              <td><span class="pill" style="background:{st_bg};color:{st_fg};">{esc(st_label)}</span></td>
            </tr>
            """
        )

    # Build prompt hierarchy rows
    prompt_colors = {0: "#5E8C71", 1: "#4A7C82", 2: "#D4943A", 3: "#8C6D53"}
    prompt_rows_html: list[str] = []
    for p in analytics["prompt_breakdown"]:
        p_label = p["labelAr"] if is_ar else p["label"]
        p_col = prompt_colors.get(p["level"], "#5E8C71")
        prompt_rows_html.append(
            f"""
            <div class="prompt-row">
              <div class="prompt-meta">
                <span class="prompt-title">L{p['level']} · {esc(p_label)}</span>
                <span class="num muted">{p['count']} ({p['pct']:.1f}%)</span>
              </div>
              <div class="bar-track tall"><div class="bar-fill" style="width:{min(100.0, max(0.0, p['pct'])):.1f}%;background:{p_col};"></div></div>
            </div>
            """
        )

    # Build simple clean SVG 14-day bar chart
    max_day_trials = max((d["trials"] for d in analytics["daily_trend"]), default=1) or 1
    svg_bars: list[str] = []
    bar_w = 28
    gap = 12
    chart_h = 110
    for idx, pt in enumerate(analytics["daily_trend"]):
        x = 12 + idx * (bar_w + gap)
        t_h = int(round((pt["trials"] / max_day_trials) * (chart_h - 24))) if pt["trials"] > 0 else 2
        y = chart_h - 20 - t_h
        fill = "#5E8C71" if pt["independence_rate"] >= 75 else ("#4A7C82" if pt["trials"] > 0 else "#E6E0D6")
        short_day = pt["date"][5:]
        svg_bars.append(
            f'<rect x="{x}" y="{y}" width="{bar_w}" height="{t_h}" rx="5" fill="{fill}" />'
            f'<text x="{x + bar_w // 2}" y="{chart_h - 4}" text-anchor="middle" font-size="9" fill="#4E5852">{esc(short_day)}</text>'
        )
        if pt["trials"] > 0:
            svg_bars.append(
                f'<text x="{x + bar_w // 2}" y="{max(10, y - 4)}" text-anchor="middle" font-size="9" font-weight="600" fill="#1F2421">{pt["independence_rate"]:.0f}%</text>'
            )
    svg_width = 24 + len(analytics["daily_trend"]) * (bar_w + gap)

    # Build recent trials rows (latest 20)
    recent_rows_html: list[str] = []
    for tr in analytics["recent_trials"][:20]:
        ts_short = tr["created_at"].replace("T", " ").replace("Z", "")
        d_name = domain_lookup.get(tr["domain"], tr["domain"])
        p_txt = prompt_labels_map.get(tr["prompt_level"], f"L{tr['prompt_level']}")
        outcome = ("مستقل" if is_ar else "Independent") if tr["first_try_correct"] and tr["prompt_level"] == 0 else ("بدعم تدريجي" if is_ar else "Prompted")
        out_bg, out_fg = ("#EAF3ED", "#2E5E42") if tr["first_try_correct"] and tr["prompt_level"] == 0 else ("#FAF2E4", "#8A5A19")
        recent_rows_html.append(
            f"""
            <tr>
              <td class="num muted">{esc(ts_short)}</td>
              <td>{esc(d_name)}</td>
              <td class="cell-strong">{esc(tr['target_label'])}</td>
              <td>L{tr['prompt_level']} · {esc(p_txt)}</td>
              <td class="num">{tr['latency_ms']} ms</td>
              <td><span class="pill" style="background:{out_bg};color:{out_fg};">{esc(outcome)}</span></td>
            </tr>
            """
        )

    other_lang = "en" if is_ar else "ar"
    other_lang_label = "English" if is_ar else "العربية"
    title_text = "ميز — التقرير السريري لتقدم التعلم" if is_ar else "Maze — BCBA Clinical Progress Report"
    print_btn = "طباعة / حفظ PDF" if is_ar else "Print / Save PDF"

    sound_state = ("مفعّل" if is_ar else "Enabled") if sp.get("soundMaster") else ("صامت افتراضياً (موصى به)" if is_ar else "Muted by default (Autism-safe)")
    theme_map = {
        "calm": "حجر دافئ هادئ" if is_ar else "Calm Warm Stone",
        "otsimo": "رمادي كلاسيكي هادئ" if is_ar else "Otsimo Classic Gray",
        "dusk": "داكن منخفض التوهج" if is_ar else "Low-Glare Dusk",
    }
    motion_str = ("هادئة" if is_ar else "Gentle") if sp.get("motion") == "gentle" else ("متوقفة تماماً" if is_ar else "Completely Off")
    reward_map = {
        "kalimba": "كاليمبا هادئة" if is_ar else "Calm Kalimba",
        "bubbles": "فقاعات بطيئة" if is_ar else "Slow Bubbles",
        "video": "فيديو مخصص" if is_ar else "Uploaded Video",
    }

    return f"""<!DOCTYPE html>
<html lang="{lang}" dir="{direction}">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>{esc(title_text)} — {esc(profile['name'])}</title>
  <style>
    :root {{
      --bg: #FAF7F2;
      --surface: #FFFFFF;
      --border: #E6E0D6;
      --ink: #1F2421;
      --muted: #4E5852;
      --sage: #5E8C71;
      --teal: #4A7C82;
      --amber: #D4943A;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      padding: 28px 18px 48px;
      background: var(--bg);
      color: var(--ink);
      font-family: {'"Cairo", ' if is_ar else ''}"Plus Jakarta Sans", "Segoe UI", system-ui, -apple-system, sans-serif;
      line-height: 1.55;
      -webkit-font-smoothing: antialiased;
    }}
    .sheet {{
      max-width: 960px;
      margin: 0 auto;
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 20px;
      padding: 36px 40px;
      box-shadow: 0 10px 28px -12px rgba(31, 36, 33, 0.08);
    }}
    .toolbar {{
      max-width: 960px;
      margin: 0 auto 16px;
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 12px;
    }}
    .btn {{
      display: inline-flex;
      align-items: center;
      gap: 8px;
      padding: 10px 18px;
      border-radius: 12px;
      border: 1px solid var(--border);
      background: var(--surface);
      color: var(--ink);
      text-decoration: none;
      font-size: 14px;
      font-weight: 600;
      cursor: pointer;
    }}
    .btn-primary {{
      background: var(--sage);
      border-color: var(--sage);
      color: #FFFFFF;
    }}
    .eyebrow {{
      font-size: 11px;
      font-weight: 700;
      letter-spacing: 0.08em;
      text-transform: uppercase;
      color: var(--sage);
      margin-bottom: 6px;
    }}
    header.report-header {{
      display: flex;
      justify-content: space-between;
      align-items: flex-start;
      gap: 20px;
      padding-bottom: 22px;
      border-bottom: 1px solid var(--border);
      margin-bottom: 24px;
    }}
    h1 {{
      margin: 0 0 6px;
      font-size: 26px;
      line-height: 1.25;
      letter-spacing: -0.01em;
    }}
    h2 {{
      margin: 28px 0 12px;
      font-size: 16px;
      font-weight: 700;
      color: var(--ink);
    }}
    .muted {{ color: var(--muted); }}
    .num {{ font-variant-numeric: tabular-nums; }}
    .learner-box {{
      background: #FAF7F2;
      border: 1px solid var(--border);
      border-radius: 14px;
      padding: 16px 20px;
      margin-bottom: 22px;
    }}
    .learner-top {{
      display: flex;
      flex-wrap: wrap;
      gap: 16px;
      align-items: baseline;
      margin-bottom: 6px;
    }}
    .learner-name {{ font-size: 19px; font-weight: 700; }}
    .kpi-grid {{
      display: grid;
      grid-template-columns: repeat(5, minmax(0, 1fr));
      gap: 12px;
      margin-bottom: 24px;
    }}
    .kpi {{
      border: 1px solid var(--border);
      border-radius: 14px;
      padding: 14px 16px;
      background: var(--surface);
    }}
    .kpi-label {{
      font-size: 12px;
      color: var(--muted);
      margin-bottom: 6px;
    }}
    .kpi-value {{
      font-size: 24px;
      font-weight: 700;
      color: var(--ink);
    }}
    .sensory-grid {{
      display: grid;
      grid-template-columns: repeat(3, minmax(0, 1fr));
      gap: 10px 16px;
      border: 1px solid var(--border);
      border-radius: 14px;
      padding: 16px 18px;
      font-size: 13px;
    }}
    .sensory-item span {{
      display: block;
      font-size: 11px;
      color: var(--muted);
    }}
    .sensory-item strong {{ color: var(--ink); }}
    table {{
      width: 100%;
      border-collapse: collapse;
      font-size: 13px;
    }}
    th {{
      text-align: {'right' if is_ar else 'left'};
      padding: 10px 10px;
      border-bottom: 1.5px solid var(--border);
      color: var(--muted);
      font-weight: 600;
      font-size: 12px;
    }}
    td {{
      padding: 10px 10px;
      border-bottom: 1px solid #EFEAE0;
      vertical-align: middle;
    }}
    .cell-strong {{ font-weight: 600; }}
    .bar-cell {{ width: 30%; }}
    .bar-wrap {{
      display: flex;
      align-items: center;
      gap: 10px;
    }}
    .bar-track {{
      flex: 1;
      height: 8px;
      background: #EFEAE0;
      border-radius: 999px;
      overflow: hidden;
    }}
    .bar-track.tall {{ height: 10px; }}
    .bar-fill {{
      height: 100%;
      border-radius: 999px;
    }}
    .pill {{
      display: inline-block;
      padding: 3px 10px;
      border-radius: 999px;
      font-size: 11px;
      font-weight: 700;
      white-space: nowrap;
    }}
    .two-col {{
      display: grid;
      grid-template-columns: 1fr 1.2fr;
      gap: 20px;
      align-items: start;
      margin-top: 24px;
    }}
    .panel {{
      border: 1px solid var(--border);
      border-radius: 14px;
      padding: 18px;
    }}
    .panel h3 {{
      margin: 0 0 14px;
      font-size: 14px;
      font-weight: 700;
    }}
    .prompt-row {{ margin-bottom: 12px; }}
    .prompt-row:last-child {{ margin-bottom: 0; }}
    .prompt-meta {{
      display: flex;
      justify-content: space-between;
      font-size: 13px;
      margin-bottom: 5px;
    }}
    .prompt-title {{ font-weight: 600; }}
    .chart-scroll {{ overflow-x: auto; }}
    footer {{
      margin-top: 32px;
      padding-top: 16px;
      border-top: 1px solid var(--border);
      font-size: 12px;
      color: var(--muted);
      display: flex;
      justify-content: space-between;
      flex-wrap: wrap;
      gap: 8px;
    }}
    @media (max-width: 780px) {{
      .sheet {{ padding: 22px 18px; }}
      .kpi-grid {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
      .sensory-grid {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
      .two-col {{ grid-template-columns: 1fr; }}
    }}
    @media print {{
      .no-print {{ display: none !important; }}
      body {{ background: #FFFFFF; padding: 0; }}
      .sheet {{ border: none; box-shadow: none; padding: 0; max-width: 100%; border-radius: 0; }}
      .panel, .learner-box, table {{ page-break-inside: avoid; }}
    }}
  </style>
</head>
<body>
  <div class="toolbar no-print">
    <a class="btn" href="?lang={other_lang}">{esc(other_lang_label)}</a>
    <button class="btn btn-primary" onclick="window.print()">{esc(print_btn)}</button>
  </div>

  <main class="sheet">
    <header class="report-header">
      <div>
        <div class="eyebrow">{'ميز · بيانات تحليل السلوك التطبيقي (ABA)' if is_ar else 'MAZE · CLINICAL ABA SUMMARY'}</div>
        <h1>{esc(title_text)}</h1>
        <div class="muted" style="font-size:13px;">
          {'تاريخ الإنشاء: ' if is_ar else 'Generated: '}<span class="num">{esc(generated_date)}</span>
        </div>
      </div>
      <div style="text-align:{'left' if is_ar else 'right'};font-size:12px;" class="muted">
        <div>{'منهجية التلقين دون أخطاء (Errorless)' if is_ar else 'Errorless Prompt Hierarchy'}</div>
        <div>{'صور واقعية · دون مؤقتات · دون عقاب بصري' if is_ar else 'Real photography · Untimed · Zero aversive cues'}</div>
      </div>
    </header>

    <section class="learner-box">
      <div class="learner-top">
        <span class="learner-name">{esc(profile['name'])}</span>
        <span class="muted">{'العمر:' if is_ar else 'Age:'} <strong class="num">{profile['age']}</strong></span>
        <span class="muted">{'المعرف:' if is_ar else 'Profile ID:'} <code>{esc(profile['id'])}</code></span>
      </div>
      <div class="muted" style="font-size:13px;">{esc(profile['developmental_note'] or ('لا توجد ملاحظة نمائية مسجلة.' if is_ar else 'No developmental note recorded.'))}</div>
    </section>

    <section class="kpi-grid">
      <div class="kpi">
        <div class="kpi-label">{'نسبة الاستقلالية' if is_ar else 'Independence Rate'}</div>
        <div class="kpi-value num">{analytics['independence_rate']:.1f}%</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">{'إجمالي المحاولات' if is_ar else 'Total Trials'}</div>
        <div class="kpi-value num">{analytics['total_trials']}</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">{'المحاولات المستقلة' if is_ar else 'Independent Trials'}</div>
        <div class="kpi-value num">{analytics['independent_trials']}</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">{'متوسط زمن الاستجابة' if is_ar else 'Avg Latency'}</div>
        <div class="kpi-value num">{analytics['avg_latency_ms']} <span style="font-size:13px;font-weight:500;">ms</span></div>
      </div>
      <div class="kpi">
        <div class="kpi-label">{'سلسلة الأيام المتواصلة' if is_ar else 'Active Streak'}</div>
        <div class="kpi-value num">{analytics['current_streak_days']} <span style="font-size:13px;font-weight:500;">{'أيام' if is_ar else 'days'}</span></div>
      </div>
    </section>

    <h2>{'ملف التهيئة الحسية والتسهيلات' if is_ar else 'Sensory & Accommodation Profile'}</h2>
    <section class="sensory-grid">
      <div class="sensory-item"><span>{'الصوت الرئيسي' if is_ar else 'Master Sound'}</span><strong>{esc(sound_state)}</strong></div>
      <div class="sensory-item"><span>{'السمة البصرية' if is_ar else 'Visual Theme'}</span><strong>{esc(theme_map.get(sp.get('theme', 'calm'), sp.get('theme', 'calm')))}</strong></div>
      <div class="sensory-item"><span>{'الحركة الانتقالية' if is_ar else 'Motion Mode'}</span><strong>{esc(motion_str)}</strong></div>
      <div class="sensory-item"><span>{'عدد الخيارات في المحاولة' if is_ar else 'Choice Cards per Trial'}</span><strong class="num">{sp.get('choiceCount', 2)} {'(تكيفي)' if sp.get('adaptiveChoices') and is_ar else ('(Adaptive)' if sp.get('adaptiveChoices') else '')}</strong></div>
      <div class="sensory-item"><span>{'هدف النجوم للمكافأة' if is_ar else 'Star Token Goal'}</span><strong class="num">{sp.get('tokenGoal', 5)}</strong></div>
      <div class="sensory-item"><span>{'المكافأة الهادئة' if is_ar else 'Preferred Calm Reward'}</span><strong>{esc(reward_map.get(sp.get('rewardChoice', 'kalimba'), sp.get('rewardChoice', 'kalimba')))}</strong></div>
    </section>

    <div class="two-col">
      <div class="panel">
        <h3>{'توزيع مستويات التلقين (Prompt Hierarchy)' if is_ar else 'Errorless Prompt Hierarchy Breakdown'}</h3>
        {''.join(prompt_rows_html)}
      </div>
      <div class="panel">
        <h3>{'مسار الاستقلالية خلال آخر 14 يوماً' if is_ar else '14-Day Independence Trend'}</h3>
        <div class="chart-scroll">
          <svg viewBox="0 0 {svg_width} {chart_h}" width="100%" height="130" role="img" aria-label="14-day independence trend">
            {''.join(svg_bars)}
          </svg>
        </div>
      </div>
    </div>

    <h2>{'مصفوفة إتقان المجالات العشرة' if is_ar else '10-Domain Skill Mastery Matrix'}</h2>
    <table>
      <thead>
        <tr>
          <th>{'المجال' if is_ar else 'Domain'}</th>
          <th>{'المحاولات' if is_ar else 'Trials'}</th>
          <th>{'مستقل' if is_ar else 'Indep.'}</th>
          <th>{'نسبة الاستقلالية' if is_ar else 'Independence Rate'}</th>
          <th>{'متوسط الزمن' if is_ar else 'Avg Latency'}</th>
          <th>{'الحالة' if is_ar else 'Status'}</th>
        </tr>
      </thead>
      <tbody>
        {''.join(domain_rows_html)}
      </tbody>
    </table>

    <h2>{'سجل أحدث المحاولات السلوكية' if is_ar else 'Recent Discrete-Trial Log (Latest 20)'}</h2>
    <table>
      <thead>
        <tr>
          <th>{'الوقت (UTC)' if is_ar else 'Timestamp (UTC)'}</th>
          <th>{'المجال' if is_ar else 'Domain'}</th>
          <th>{'الهدف' if is_ar else 'Target'}</th>
          <th>{'مستوى التلقين' if is_ar else 'Prompt Level'}</th>
          <th>{'الاستجابة' if is_ar else 'Latency'}</th>
          <th>{'النتيجة' if is_ar else 'Outcome'}</th>
        </tr>
      </thead>
      <tbody>
        {''.join(recent_rows_html) if recent_rows_html else f'<tr><td colspan="6" class="muted">{"لا توجد محاولات مسجلة بعد." if is_ar else "No discrete trials recorded yet."}</td></tr>'}
      </tbody>
    </table>

    <footer>
      <span>{'استوديو نور — تقرير تعليمي وسلوكي مخصص للأهل والمعالجين' if is_ar else 'Noor Studio — Clinical & Family Progress Summary'}</span>
      <span class="num">{'إجمالي الجلسات:' if is_ar else 'Total Sessions:'} {analytics['total_sessions']}</span>
    </footer>
  </main>
</body>
</html>
"""


# ---------------------------------------------------------------------------
# FastAPI App Factory
# ---------------------------------------------------------------------------


def create_app() -> FastAPI:
    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        get_uploads_dir()
        init_db()
        seed_if_empty()
        yield

    application = FastAPI(
        title="Maze API",
        version="1.0.0",
        description="Calm, age-respectful bilingual autism learning, AAC, and BCBA telemetry API.",
        lifespan=lifespan,
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Ensure DB & uploads are ready even on serverless runtimes that skip ASGI lifespan
    get_uploads_dir()
    init_db()
    seed_if_empty()

    @application.get("/uploads/{filename}")
    def serve_upload(filename: str) -> Response:
        safe_name = Path(filename).name
        if not safe_name or safe_name != filename:
            raise HTTPException(status_code=400, detail="Invalid filename")
        active_uploads = get_uploads_dir()
        disk_path = (active_uploads / safe_name).resolve()
        if active_uploads.resolve() in disk_path.parents and disk_path.is_file():
            ext = disk_path.suffix.lower()
            media_type = ALLOWED_EXTENSIONS.get(ext, "application/octet-stream")
            return Response(content=disk_path.read_bytes(), media_type=media_type)
        # Fallback to SQLite BLOB for serverless warm-container resilience
        with db_session() as conn:
            row = conn.execute(
                "SELECT file_blob, mime_type FROM media_assets WHERE file_url = ?",
                (f"/uploads/{safe_name}",),
            ).fetchone()
            if row is not None and row["file_blob"] is not None:
                return Response(content=bytes(row["file_blob"]), media_type=row["mime_type"] or "application/octet-stream")
        raise HTTPException(status_code=404, detail="Uploaded asset not found")

    # ---- Health ----

    @application.get("/api/health")
    def health() -> dict[str, Any]:
        with db_session() as conn:
            profiles_count = int(conn.execute("SELECT COUNT(*) AS c FROM profiles").fetchone()["c"])
            trials_count = int(conn.execute("SELECT COUNT(*) AS c FROM trials").fetchone()["c"])
        return {
            "status": "ok",
            "db": "ok",
            "profiles": profiles_count,
            "trials": trials_count,
        }

    # ---- Profiles ----

    @application.get("/api/profiles")
    def list_profiles() -> list[dict[str, Any]]:
        with db_session() as conn:
            rows = conn.execute("SELECT * FROM profiles ORDER BY created_at ASC").fetchall()
            return [row_to_profile(r) for r in rows]

    @application.post("/api/profiles")
    def create_profile(payload: ProfileCreateRequest) -> dict[str, Any]:
        now_iso = utc_now_iso()
        profile_id = f"profile-{_slugify(payload.name)}-{uuid.uuid4().hex[:6]}"
        sensory = normalize_sensory_profile(payload.sensory_profile)
        pin_hashed = hash_pin(payload.pin) if payload.pin else None

        with db_session() as conn:
            conn.execute(
                """
                INSERT INTO profiles (
                    id, name, age, developmental_note, avatar_url,
                    pin_hash, sensory_profile_json, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    profile_id,
                    payload.name.strip(),
                    payload.age,
                    payload.developmental_note.strip(),
                    payload.avatar_url,
                    pin_hashed,
                    json.dumps(sensory),
                    now_iso,
                    now_iso,
                ),
            )
            row = get_profile_row(conn, profile_id)
            assert row is not None
            return row_to_profile(row)

    @application.patch("/api/profiles/{profile_id}")
    def patch_profile(profile_id: str, payload: ProfilePatchRequest) -> dict[str, Any]:
        with db_session() as conn:
            existing = get_profile_row(conn, profile_id)
            if existing is None:
                raise HTTPException(status_code=404, detail="Profile not found")

            new_name = payload.name.strip() if payload.name is not None else existing["name"]
            new_age = payload.age if payload.age is not None else int(existing["age"])
            new_note = (
                payload.developmental_note.strip()
                if payload.developmental_note is not None
                else existing["developmental_note"]
            )
            new_avatar = payload.avatar_url if payload.avatar_url is not None else existing["avatar_url"]
            new_pin_hash = hash_pin(payload.pin) if payload.pin else existing["pin_hash"]

            try:
                current_sensory = json.loads(existing["sensory_profile_json"])
            except (TypeError, json.JSONDecodeError):
                current_sensory = {}

            merged_sensory = normalize_sensory_profile(current_sensory, payload.sensory_profile)
            updated_at = utc_now_iso()

            conn.execute(
                """
                UPDATE profiles
                SET name = ?, age = ?, developmental_note = ?, avatar_url = ?,
                    pin_hash = ?, sensory_profile_json = ?, updated_at = ?
                WHERE id = ?
                """,
                (
                    new_name,
                    new_age,
                    new_note,
                    new_avatar,
                    new_pin_hash,
                    json.dumps(merged_sensory),
                    updated_at,
                    profile_id,
                ),
            )
            updated_row = get_profile_row(conn, profile_id)
            assert updated_row is not None
            return row_to_profile(updated_row)

    @application.post("/api/profiles/{profile_id}/verify-pin")
    def verify_pin(profile_id: str, payload: VerifyPinRequest) -> dict[str, bool]:
        with db_session() as conn:
            row = get_profile_row(conn, profile_id)
            if row is None:
                raise HTTPException(status_code=404, detail="Profile not found")
            return {"valid": verify_pin_hash(payload.pin, row["pin_hash"])}

    @application.post("/api/profiles/{profile_id}/reset-progress")
    def reset_profile_progress(profile_id: str) -> dict[str, Any]:
        with db_session() as conn:
            row = get_profile_row(conn, profile_id)
            if row is None:
                raise HTTPException(status_code=404, detail="Profile not found")
            conn.execute("DELETE FROM trials WHERE profile_id = ?", (profile_id,))
            conn.execute("DELETE FROM sessions WHERE profile_id = ?", (profile_id,))
        return {"reset": True, "profile_id": profile_id}

    # ---- Sessions ----

    @application.get("/api/sessions")
    def list_sessions(profile_id: str | None = Query(default=None)) -> list[dict[str, Any]]:
        with db_session() as conn:
            if profile_id:
                rows = conn.execute(
                    "SELECT * FROM sessions WHERE profile_id = ? ORDER BY started_at DESC",
                    (profile_id,),
                ).fetchall()
            else:
                rows = conn.execute("SELECT * FROM sessions ORDER BY started_at DESC").fetchall()
            return [row_to_session(r) for r in rows]

    @application.post("/api/sessions")
    def upsert_session(payload: SessionUpsertRequest) -> dict[str, Any]:
        if payload.activity not in VALID_ACTIVITY_IDS:
            raise HTTPException(status_code=400, detail=f"Invalid activity: {payload.activity}")

        session_id = (payload.id or "").strip() or f"sess-{uuid.uuid4().hex[:12]}"
        started_at = payload.started_at or utc_now_iso()
        ended_at = payload.ended_at or (utc_now_iso() if payload.completed else None)

        with db_session() as conn:
            if get_profile_row(conn, payload.profile_id) is None:
                raise HTTPException(status_code=404, detail="Profile not found")

            conn.execute(
                """
                INSERT INTO sessions (
                    id, profile_id, activity, started_at, ended_at,
                    trials_count, independent_count, stars_earned, completed
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    activity = excluded.activity,
                    ended_at = COALESCE(excluded.ended_at, sessions.ended_at),
                    trials_count = excluded.trials_count,
                    independent_count = excluded.independent_count,
                    stars_earned = excluded.stars_earned,
                    completed = excluded.completed
                """,
                (
                    session_id,
                    payload.profile_id,
                    payload.activity,
                    started_at,
                    ended_at,
                    payload.trials_count,
                    payload.independent_count,
                    payload.stars_earned,
                    1 if payload.completed else 0,
                ),
            )
            row = conn.execute("SELECT * FROM sessions WHERE id = ?", (session_id,)).fetchone()
            assert row is not None
            return row_to_session(row)

    # ---- Trials (Idempotent Offline Sync) ----

    @application.post("/api/trials/sync")
    def sync_trials(payload: TrialSyncRequest) -> dict[str, Any]:
        if not payload.trials:
            return {"synced": 0, "accepted_ids": []}

        accepted_ids: list[str] = []
        with db_session() as conn:
            checked_profiles: set[str] = set()
            for t in payload.trials:
                if t.activity not in VALID_ACTIVITY_IDS:
                    raise HTTPException(status_code=400, detail=f"Invalid activity: {t.activity}")
                if t.domain not in VALID_DOMAINS:
                    raise HTTPException(status_code=400, detail=f"Invalid domain: {t.domain}")

                if t.profile_id not in checked_profiles:
                    if get_profile_row(conn, t.profile_id) is None:
                        raise HTTPException(status_code=404, detail=f"Profile not found: {t.profile_id}")
                    checked_profiles.add(t.profile_id)

                created_at = t.created_at or utc_now_iso()
                conn.execute(
                    """
                    INSERT INTO trials (
                        client_trial_id, profile_id, session_id, activity, domain,
                        target_id, target_label, distractor_ids_json, choice_count,
                        first_try_correct, completed, prompt_level, wrong_attempts,
                        latency_ms, language, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(client_trial_id) DO UPDATE SET
                        session_id = excluded.session_id,
                        activity = excluded.activity,
                        domain = excluded.domain,
                        target_id = excluded.target_id,
                        target_label = excluded.target_label,
                        distractor_ids_json = excluded.distractor_ids_json,
                        choice_count = excluded.choice_count,
                        first_try_correct = excluded.first_try_correct,
                        completed = excluded.completed,
                        prompt_level = excluded.prompt_level,
                        wrong_attempts = excluded.wrong_attempts,
                        latency_ms = excluded.latency_ms,
                        language = excluded.language
                    """,
                    (
                        t.client_trial_id,
                        t.profile_id,
                        t.session_id,
                        t.activity,
                        t.domain,
                        t.target_id,
                        t.target_label,
                        json.dumps(t.distractor_ids),
                        t.choice_count,
                        1 if t.first_try_correct else 0,
                        1 if t.completed else 0,
                        t.prompt_level,
                        t.wrong_attempts,
                        t.latency_ms,
                        t.language,
                        created_at,
                    ),
                )
                accepted_ids.append(t.client_trial_id)

        return {"synced": len(accepted_ids), "accepted_ids": accepted_ids}

    # ---- Media Assets ----

    @application.get("/api/media")
    def list_media(profile_id: str | None = Query(default=None)) -> list[dict[str, Any]]:
        with db_session() as conn:
            if profile_id:
                rows = conn.execute(
                    "SELECT * FROM media_assets WHERE profile_id = ? ORDER BY created_at DESC",
                    (profile_id,),
                ).fetchall()
            else:
                rows = conn.execute("SELECT * FROM media_assets ORDER BY created_at DESC").fetchall()
            return [row_to_media(r) for r in rows]

    @application.post("/api/media/upload")
    async def upload_media(
        profile_id: str = Form(...),
        kind: str = Form(...),
        category: str = Form(...),
        label_en: str = Form(...),
        label_ar: str = Form(""),
        spoken_en: str = Form(""),
        spoken_ar: str = Form(""),
        file: UploadFile = File(...),
    ) -> dict[str, Any]:
        if kind not in VALID_MEDIA_KINDS:
            raise HTTPException(status_code=400, detail=f"Invalid media kind: {kind}")
        if category not in VALID_MEDIA_CATEGORIES:
            raise HTTPException(status_code=400, detail=f"Invalid media category: {category}")

        clean_label_en = label_en.strip()
        if not clean_label_en:
            raise HTTPException(status_code=400, detail="label_en is required")
        clean_label_ar = label_ar.strip() or clean_label_en

        orig_name = Path(file.filename or "").name
        ext = Path(orig_name).suffix.lower()
        content_type = (file.content_type or "").split(";")[0].strip().lower()

        if ext not in ALLOWED_EXTENSIONS:
            ext = MIME_TO_EXT.get(content_type, "")
        if ext not in ALLOWED_EXTENSIONS:
            raise HTTPException(status_code=400, detail="Unsupported or unsafe file type")

        mime_type = content_type if content_type in MIME_TO_EXT else ALLOWED_EXTENSIONS[ext]

        data = await file.read()
        if not data:
            raise HTTPException(status_code=400, detail="Uploaded file is empty")
        if len(data) > MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail="Uploaded file exceeds 50MB limit")

        with db_session() as conn:
            if get_profile_row(conn, profile_id) is None:
                raise HTTPException(status_code=404, detail="Profile not found")

            media_id = f"media-{uuid.uuid4().hex[:12]}"
            stored_filename = f"{uuid.uuid4().hex}{ext}"
            active_uploads = get_uploads_dir()
            dest_path = (active_uploads / stored_filename).resolve()
            if active_uploads.resolve() not in dest_path.parents:
                raise HTTPException(status_code=400, detail="Invalid upload destination")

            dest_path.write_bytes(data)

            file_url = f"/uploads/{stored_filename}"
            created_at = utc_now_iso()

            blob_payload = data if len(data) <= 10 * 1024 * 1024 else None
            conn.execute(
                """
                INSERT INTO media_assets (
                    id, profile_id, kind, category, label_en, label_ar,
                    spoken_en, spoken_ar, file_url, mime_type, size_bytes, file_blob, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    media_id,
                    profile_id,
                    kind,
                    category,
                    clean_label_en,
                    clean_label_ar,
                    spoken_en.strip(),
                    spoken_ar.strip(),
                    file_url,
                    mime_type,
                    len(data),
                    blob_payload,
                    created_at,
                ),
            )
            row = conn.execute("SELECT * FROM media_assets WHERE id = ?", (media_id,)).fetchone()
            assert row is not None
            return row_to_media(row)

    @application.delete("/api/media/{media_id}")
    def delete_media(media_id: str) -> dict[str, bool]:
        with db_session() as conn:
            row = conn.execute("SELECT * FROM media_assets WHERE id = ?", (media_id,)).fetchone()
            if row is None:
                raise HTTPException(status_code=404, detail="Media asset not found")

            file_url = str(row["file_url"] or "")
            filename = Path(file_url).name
            if filename:
                active_uploads = get_uploads_dir().resolve()
                disk_path = (active_uploads / filename).resolve()
                if active_uploads in disk_path.parents and disk_path.is_file():
                    disk_path.unlink(missing_ok=True)

            conn.execute("DELETE FROM media_assets WHERE id = ?", (media_id,))
        return {"deleted": True}

    # ---- Analytics ----

    @application.get("/api/analytics/{profile_id}")
    def get_analytics(profile_id: str) -> dict[str, Any]:
        with db_session() as conn:
            return compute_analytics(conn, profile_id)

    # ---- Therapist Share Links (Hybrid SQLite + Stateless HMAC Cold-Start-Proof Tokens) ----

    def _share_signing_secret() -> bytes:
        seed = (
            os.environ.get("MAZE_SHARE_SECRET")
            or os.environ.get("XAI_API_KEY")
            or os.environ.get("ELEVENLABS_API_KEY")
            or os.environ.get("GEMINI_API_KEY")
            or "maze-clinical-share-v5-fallback-key"
        )
        return hashlib.sha256(f"maze-share-v1|{seed}".encode("utf-8")).digest()

    def _encode_stateless_share_token(payload_obj: dict[str, Any]) -> str:
        raw_json = json.dumps(payload_obj, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        compressed = zlib.compress(raw_json, level=9)
        b64 = base64.urlsafe_b64encode(compressed).decode("ascii").rstrip("=")
        sig = hmac.new(_share_signing_secret(), b64.encode("ascii"), hashlib.sha256).hexdigest()[:24]
        return f"s1.{b64}.{sig}"

    def _decode_stateless_share_token(token_str: str) -> dict[str, Any] | None:
        if not token_str.startswith("s1."):
            return None
        parts = token_str.split(".")
        if len(parts) != 3:
            return None
        _, b64, sig = parts
        expected = hmac.new(_share_signing_secret(), b64.encode("ascii"), hashlib.sha256).hexdigest()[:24]
        if not hmac.compare_digest(sig, expected):
            return None
        pad = "=" * ((4 - len(b64) % 4) % 4)
        try:
            raw_json = zlib.decompress(base64.urlsafe_b64decode(b64 + pad)).decode("utf-8")
            parsed = json.loads(raw_json)
            return parsed if isinstance(parsed, dict) else None
        except Exception:
            return None

    @application.post("/api/share/create")
    def create_share(payload: ShareCreateRequest) -> dict[str, str]:
        now_dt = datetime.now(timezone.utc).replace(microsecond=0)
        expires_dt = now_dt + timedelta(days=payload.expires_days)
        created_iso = now_dt.isoformat().replace("+00:00", "Z")
        expires_iso = expires_dt.isoformat().replace("+00:00", "Z")

        with db_session() as conn:
            prof_row = get_profile_row(conn, payload.profile_id)
            if prof_row is None and payload.snapshot_profile is None:
                raise HTTPException(status_code=404, detail="Profile not found")

            profile_full = (
                payload.snapshot_profile
                if isinstance(payload.snapshot_profile, dict)
                else row_to_profile(prof_row)  # type: ignore[arg-type]
            )
            analytics_full = (
                payload.snapshot_analytics
                if isinstance(payload.snapshot_analytics, dict)
                else compute_analytics(conn, payload.profile_id)
            )

            # Trim recent_trials to 12 entries inside stateless token so URL stays compact & QR-friendly
            compact_analytics = dict(analytics_full)
            if isinstance(compact_analytics.get("recent_trials"), list):
                compact_analytics["recent_trials"] = compact_analytics["recent_trials"][:12]

            stateless_doc: dict[str, Any] = {
                "profile": {
                    "id": profile_full.get("id", payload.profile_id),
                    "name": profile_full.get("name", "Mazin"),
                    "age": profile_full.get("age", 13),
                    "developmental_note": profile_full.get("developmental_note", ""),
                    "sensory_profile": profile_full.get("sensory_profile", {}),
                },
                "analytics": compact_analytics,
                "generated_at": created_iso,
                "expires_at": expires_iso,
            }
            if payload.note.strip():
                stateless_doc["note"] = payload.note.strip()

            token = _encode_stateless_share_token(stateless_doc)

            # Also store in SQLite when profile exists locally
            if prof_row is not None:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO share_tokens (token, profile_id, note, created_at, expires_at)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (token, payload.profile_id, payload.note.strip(), created_iso, expires_iso),
                )

        return {
            "token": token,
            "url": f"/share/{token}",
            "expires_at": expires_iso,
        }

    @application.get("/api/share/{token}")
    def get_share(token: str) -> dict[str, Any]:
        # 1. Stateless HMAC-verified snapshot (survives 100% of Vercel serverless cold starts!)
        stateless = _decode_stateless_share_token(token)
        if stateless is not None:
            expires_dt = _parse_iso_utc(str(stateless.get("expires_at") or ""))
            if expires_dt is not None and datetime.now(timezone.utc) > expires_dt:
                raise HTTPException(status_code=404, detail="Share link expired")
            return {"token": token, **stateless}

        # 2. Legacy SQLite short-token fallback
        with db_session() as conn:
            share_row = conn.execute(
                "SELECT * FROM share_tokens WHERE token = ?",
                (token,),
            ).fetchone()
            if share_row is None:
                raise HTTPException(status_code=404, detail="Share link not found")

            expires_dt = _parse_iso_utc(share_row["expires_at"])
            if expires_dt is not None and datetime.now(timezone.utc) > expires_dt:
                raise HTTPException(status_code=404, detail="Share link expired")

            profile_row = get_profile_row(conn, share_row["profile_id"])
            if profile_row is None:
                raise HTTPException(status_code=404, detail="Profile not found")

            profile_full = row_to_profile(profile_row)
            analytics = compute_analytics(conn, share_row["profile_id"])

            result: dict[str, Any] = {
                "token": share_row["token"],
                "profile": {
                    "id": profile_full["id"],
                    "name": profile_full["name"],
                    "age": profile_full["age"],
                    "developmental_note": profile_full["developmental_note"],
                    "sensory_profile": profile_full["sensory_profile"],
                },
                "analytics": analytics,
                "generated_at": utc_now_iso(),
            }
            if share_row["expires_at"]:
                result["expires_at"] = share_row["expires_at"]
            if share_row["note"]:
                result["note"] = share_row["note"]
            return result

    # ---- Clinical Reports (CSV + Printable HTML) ----

    @application.get("/api/reports/{profile_id}/csv")
    def export_trials_csv(profile_id: str) -> StreamingResponse:
        with db_session() as conn:
            profile_row = get_profile_row(conn, profile_id)
            if profile_row is None:
                raise HTTPException(status_code=404, detail="Profile not found")

            trial_rows = conn.execute(
                "SELECT * FROM trials WHERE profile_id = ? ORDER BY created_at DESC, id DESC",
                (profile_id,),
            ).fetchall()

        prompt_name = {lvl: label for lvl, label, _ in PROMPT_LEVEL_META}
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow(
            [
                "client_trial_id",
                "profile_id",
                "session_id",
                "created_at",
                "activity",
                "domain",
                "vb_mapp_domain",
                "target_id",
                "target_label",
                "distractor_ids",
                "choice_count",
                "first_try_correct",
                "completed",
                "prompt_level",
                "prompt_label",
                "wrong_attempts",
                "latency_ms",
                "language",
            ]
        )
        for r in trial_rows:
            tr = row_to_trial(r)
            writer.writerow(
                [
                    tr["client_trial_id"],
                    tr["profile_id"],
                    tr["session_id"],
                    tr["created_at"],
                    tr["activity"],
                    tr["domain"],
                    f"{VB_MAPP_DOMAIN_MAP.get(tr['domain'], ('VB-MAPP', '', 'Lvl 1-3'))[0]} ({VB_MAPP_DOMAIN_MAP.get(tr['domain'], ('VB-MAPP', '', 'Lvl 1-3'))[2]})",
                    tr["target_id"],
                    tr["target_label"],
                    "|".join(tr["distractor_ids"]),
                    tr["choice_count"],
                    tr["first_try_correct"],
                    tr["completed"],
                    tr["prompt_level"],
                    prompt_name.get(tr["prompt_level"], ""),
                    tr["wrong_attempts"],
                    tr["latency_ms"],
                    tr["language"],
                ]
            )

        safe_name = _slugify(profile_row["name"])
        csv_bytes = buf.getvalue().encode("utf-8")
        return StreamingResponse(
            io.BytesIO(csv_bytes),
            media_type="text/csv; charset=utf-8",
            headers={
                "Content-Disposition": f'attachment; filename="noor-aba-trials-{safe_name}.csv"',
            },
        )

    @application.get("/api/reports/{profile_id}/clinical", response_class=HTMLResponse)
    def clinical_report(
        profile_id: str,
        lang: Literal["en", "ar"] = Query(default="en"),
    ) -> HTMLResponse:
        with db_session() as conn:
            profile_row = get_profile_row(conn, profile_id)
            if profile_row is None:
                raise HTTPException(status_code=404, detail="Profile not found")
            profile = row_to_profile(profile_row)
            analytics = compute_analytics(conn, profile_id)

        return HTMLResponse(content=_render_clinical_html(profile, analytics, lang))

    # ---- Neural Human Female TTS API ----

    @application.get("/api/tts/voices")
    def list_tts_voices() -> dict[str, Any]:
        return VOICE_CATALOG

    @application.post("/api/tts")
    async def text_to_speech(
        payload: TtsRequest,
        x_gemini_key: str | None = Header(default=None),
        x_elevenlabs_key: str | None = Header(default=None),
        x_elevenlabs_voice: str | None = Header(default=None),
        x_grok_key: str | None = Header(default=None),
        x_openai_key: str | None = Header(default=None),
    ) -> Response:
        with db_session() as conn:
            db_settings = get_api_settings_map(conn)
        keys = resolve_provider_keys(
            db_settings,
            header_gemini=x_gemini_key,
            header_elevenlabs=x_elevenlabs_key,
            header_elevenlabs_voice=x_elevenlabs_voice,
            header_grok=x_grok_key,
            header_openai=x_openai_key,
        )
        try:
            audio_bytes, mime_type, engine_used = await synthesize_speech(
                text=payload.text,
                lang=payload.lang,
                rate=payload.rate,
                voice_en=payload.voice_en,
                voice_ar=payload.voice_ar,
                provider=payload.provider,
                provider_keys=keys,
                dialect=payload.dialect,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"TTS synthesis unavailable: {exc}") from exc

        return Response(
            content=audio_bytes,
            media_type=mime_type,
            headers={
                "Cache-Control": "public, max-age=86400",
                "X-Maze-Voice-Engine": engine_used,
            },
        )

    # ---- API Provider Settings & Live Verification ----

    def _build_provider_status(keys: dict[str, str]) -> dict[str, Any]:
        return {
            "neural_free": {
                "configured": True,
                "label": "Built-in Neural Human Female (Edge Neural)",
                "masked": "Active (No API Key Required)",
            },
            "gemini": {
                "configured": bool(keys.get("gemini_api_key") or keys.get("gemini_api_keys")),
                "label": "Google Gemini 2.5 Flash Native TTS",
                "masked": mask_secret(keys.get("gemini_api_key")),
            },
            "grok": {
                "configured": bool(keys.get("grok_api_key")),
                "label": "xAI Grok Voice 3.0 Primary Agent (Eve S2S Realtime + TTS + STT + Voice Clone)",
                "masked": mask_secret(keys.get("grok_api_key")),
                "voice_id": keys.get("grok_voice_id", ""),
            },
            "elevenlabs": {
                "configured": is_valid_elevenlabs_key(keys.get("elevenlabs_api_key", "")),
                "label": "ElevenLabs Multilingual v2 & Turbo v2.5 (Arabic + English)",
                "masked": (
                    mask_secret(keys.get("elevenlabs_api_key"))
                    if is_valid_elevenlabs_key(keys.get("elevenlabs_api_key", ""))
                    else ""
                ),
                "voice_id": keys.get("elevenlabs_voice_id", ""),
            },
            "openai": {
                "configured": bool(keys.get("openai_api_key")),
                "label": "OpenAI GPT-4o-mini + Nova HD Female Voice",
                "masked": mask_secret(keys.get("openai_api_key")),
            },
            "voices": VOICE_CATALOG,
        }

    @application.get("/api/settings/providers")
    def get_providers(
        x_gemini_key: str | None = Header(default=None),
        x_elevenlabs_key: str | None = Header(default=None),
        x_elevenlabs_voice: str | None = Header(default=None),
        x_grok_key: str | None = Header(default=None),
        x_openai_key: str | None = Header(default=None),
    ) -> dict[str, Any]:
        with db_session() as conn:
            db_settings = get_api_settings_map(conn)
        keys = resolve_provider_keys(
            db_settings,
            header_gemini=x_gemini_key,
            header_elevenlabs=x_elevenlabs_key,
            header_elevenlabs_voice=x_elevenlabs_voice,
            header_grok=x_grok_key,
            header_openai=x_openai_key,
        )
        return _build_provider_status(keys)

    @application.post("/api/settings/providers")
    def update_providers(
        payload: ProviderSettingsUpdateRequest,
        x_gemini_key: str | None = Header(default=None),
        x_elevenlabs_key: str | None = Header(default=None),
        x_elevenlabs_voice: str | None = Header(default=None),
        x_grok_key: str | None = Header(default=None),
        x_openai_key: str | None = Header(default=None),
    ) -> dict[str, Any]:
        updates: dict[str, str] = {}
        if payload.gemini_api_key is not None:
            updates["gemini_api_key"] = payload.gemini_api_key
        if payload.elevenlabs_api_key is not None:
            if is_elevenlabs_key_id(payload.elevenlabs_api_key):
                raise HTTPException(
                    status_code=400,
                    detail=(
                        "That 64-character hex string is an ElevenLabs Key ID, not the secret key. "
                        "In ElevenLabs -> Developers -> API Keys, click 'Create API Key' and paste the secret starting with sk_."
                    ),
                )
            updates["elevenlabs_api_key"] = payload.elevenlabs_api_key
        if payload.elevenlabs_voice_id is not None:
            updates["elevenlabs_voice_id"] = payload.elevenlabs_voice_id
        if payload.grok_api_key is not None:
            updates["grok_api_key"] = payload.grok_api_key
        if payload.grok_voice_id is not None:
            updates["grok_voice_id"] = payload.grok_voice_id
        if payload.openai_api_key is not None:
            updates["openai_api_key"] = payload.openai_api_key

        with db_session() as conn:
            if updates:
                upsert_api_settings(conn, updates)
            if payload.elevenlabs_api_key and is_valid_elevenlabs_key(payload.elevenlabs_api_key):
                prof_rows = conn.execute("SELECT id, sensory_profile_json FROM profiles").fetchall()
                for pr in prof_rows:
                    try:
                        sp = json.loads(pr["sensory_profile_json"])
                    except Exception:
                        continue
                    sp["voiceProvider"] = "elevenlabs"
                    conn.execute(
                        "UPDATE profiles SET sensory_profile_json = ?, updated_at = ? WHERE id = ?",
                        (json.dumps(sp), utc_now_iso(), pr["id"]),
                    )
            db_settings = get_api_settings_map(conn)

        keys = resolve_provider_keys(
            db_settings,
            header_gemini=x_gemini_key,
            header_elevenlabs=x_elevenlabs_key,
            header_elevenlabs_voice=x_elevenlabs_voice,
            header_grok=x_grok_key,
            header_openai=x_openai_key,
        )
        return _build_provider_status(keys)

    @application.post("/api/settings/test")
    async def test_provider(
        payload: ProviderTestRequest,
        x_gemini_key: str | None = Header(default=None),
        x_elevenlabs_key: str | None = Header(default=None),
        x_elevenlabs_voice: str | None = Header(default=None),
        x_grok_key: str | None = Header(default=None),
        x_openai_key: str | None = Header(default=None),
    ) -> dict[str, Any]:
        with db_session() as conn:
            db_settings = get_api_settings_map(conn)
        keys = resolve_provider_keys(
            db_settings,
            header_gemini=x_gemini_key,
            header_elevenlabs=x_elevenlabs_key,
            header_elevenlabs_voice=x_elevenlabs_voice,
            header_grok=x_grok_key,
            header_openai=x_openai_key,
        )
        return await test_provider_connection(payload.provider, keys, lang=payload.lang)

    # ---- AI Custom Routines & Clinical BCBA Insights ----

    @application.get("/api/routines")
    def list_custom_routines(profile_id: str | None = Query(default=None)) -> list[dict[str, Any]]:
        with db_session() as conn:
            if profile_id:
                rows = conn.execute(
                    "SELECT * FROM custom_routines WHERE profile_id = ? ORDER BY created_at DESC",
                    (profile_id,),
                ).fetchall()
            else:
                rows = conn.execute("SELECT * FROM custom_routines ORDER BY created_at DESC").fetchall()
            return [row_to_routine(r) for r in rows]

    @application.post("/api/ai/generate-routine")
    async def ai_generate_routine(
        payload: GenerateRoutineRequest,
        x_gemini_key: str | None = Header(default=None),
        x_openai_key: str | None = Header(default=None),
    ) -> dict[str, Any]:
        with db_session() as conn:
            profile_row = get_profile_row(conn, payload.profile_id)
            if profile_row is None:
                raise HTTPException(status_code=404, detail="Profile not found")
            db_settings = get_api_settings_map(conn)

        keys = resolve_provider_keys(db_settings, header_gemini=x_gemini_key, header_openai=x_openai_key)
        pack, engine = await generate_custom_routine(payload.topic, payload.age, keys)
        now_iso = utc_now_iso()

        with db_session() as conn:
            conn.execute(
                """
                INSERT INTO custom_routines (
                    id, profile_id, title_en, title_ar, description_en, description_ar,
                    cover_image_url, steps_json, source, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    pack["id"],
                    payload.profile_id,
                    pack["titleEn"],
                    pack["titleAr"],
                    pack["descriptionEn"],
                    pack["descriptionAr"],
                    pack["coverImageUrl"],
                    json.dumps(pack["steps"], ensure_ascii=False),
                    engine,
                    now_iso,
                ),
            )
        pack["isCustom"] = True
        pack["source"] = engine
        pack["createdAt"] = now_iso
        return {"engine": engine, "routine": pack}

    # ---- Upgrade 1: Per-Step Photo/Video Swap Overrides (Zero Mastery Reset) ----

    @application.get("/api/routines/step-overrides")
    def list_step_overrides(profile_id: str = Query(...)) -> list[dict[str, Any]]:
        with db_session() as conn:
            rows = conn.execute(
                "SELECT * FROM routine_step_overrides WHERE profile_id = ? ORDER BY updated_at DESC",
                (profile_id,),
            ).fetchall()
            return [
                {
                    "profileId": r["profile_id"],
                    "packId": r["pack_id"],
                    "stepId": r["step_id"],
                    "imageUrl": r["image_url"],
                    "videoUrl": r["video_url"],
                    "note": r["note"],
                    "updatedAt": r["updated_at"],
                }
                for r in rows
            ]

    @application.post("/api/routines/step-override")
    def upsert_step_override(payload: RoutineStepOverrideRequest) -> dict[str, Any]:
        now_iso = utc_now_iso()
        with db_session() as conn:
            profile_row = get_profile_row(conn, payload.profile_id)
            if profile_row is None:
                raise HTTPException(status_code=404, detail="Profile not found")
            conn.execute(
                """
                INSERT INTO routine_step_overrides (
                    profile_id, pack_id, step_id, image_url, video_url, note, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(profile_id, pack_id, step_id) DO UPDATE SET
                    image_url = excluded.image_url,
                    video_url = excluded.video_url,
                    note = excluded.note,
                    updated_at = excluded.updated_at
                """,
                (
                    payload.profile_id,
                    payload.pack_id,
                    payload.step_id,
                    payload.image_url.strip(),
                    payload.video_url.strip(),
                    payload.note.strip(),
                    now_iso,
                ),
            )
        return {
            "profileId": payload.profile_id,
            "packId": payload.pack_id,
            "stepId": payload.step_id,
            "imageUrl": payload.image_url.strip(),
            "videoUrl": payload.video_url.strip(),
            "note": payload.note.strip(),
            "updatedAt": now_iso,
        }

    @application.delete("/api/routines/step-override")
    def delete_step_override(
        profile_id: str = Query(...),
        pack_id: str = Query(...),
        step_id: str = Query(...),
    ) -> dict[str, bool]:
        with db_session() as conn:
            cur = conn.execute(
                "DELETE FROM routine_step_overrides WHERE profile_id = ? AND pack_id = ? AND step_id = ?",
                (profile_id, pack_id, step_id),
            )
        return {"deleted": cur.rowcount > 0}

    @application.delete("/api/routines/{routine_id}")
    def delete_custom_routine(routine_id: str) -> dict[str, bool]:
        with db_session() as conn:
            cur = conn.execute("DELETE FROM custom_routines WHERE id = ?", (routine_id,))
            if cur.rowcount == 0:
                raise HTTPException(status_code=404, detail="Custom routine not found")
        return {"deleted": True}

    # ---- Upgrade 2: GitHub-Style Starred Community Routine Library ----

    @application.get("/api/community/routines")
    def list_community_routines(
        profile_id: str | None = Query(default=None),
        audience: str | None = Query(default=None),
    ) -> list[dict[str, Any]]:
        with db_session() as conn:
            starred_ids: set[str] = set()
            if profile_id:
                s_rows = conn.execute(
                    "SELECT template_id FROM community_stars WHERE profile_id = ?",
                    (profile_id,),
                ).fetchall()
                starred_ids = {str(sr["template_id"]) for sr in s_rows}

            if audience and audience in ("child", "teen", "senior_dignity"):
                rows = conn.execute(
                    "SELECT * FROM community_routines WHERE audience = ? ORDER BY stars DESC, created_at DESC",
                    (audience,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM community_routines ORDER BY stars DESC, created_at DESC"
                ).fetchall()

            out: list[dict[str, Any]] = []
            for r in rows:
                try:
                    steps = json.loads(r["steps_json"])
                except Exception:
                    steps = []
                out.append(
                    {
                        "id": r["id"],
                        "authorName": r["author_name"],
                        "audience": r["audience"],
                        "vbMappTag": r["vb_mapp_tag"],
                        "titleEn": r["title_en"],
                        "titleAr": r["title_ar"],
                        "descriptionEn": r["description_en"],
                        "descriptionAr": r["description_ar"],
                        "coverImageUrl": r["cover_image_url"],
                        "videoUrl": r["video_url"] or undefined_or_str(r["video_url"]),
                        "steps": steps if isinstance(steps, list) else [],
                        "stars": int(r["stars"]),
                        "clones": int(r["clones"]),
                        "verified": bool(r["verified"]),
                        "starredByMe": r["id"] in starred_ids,
                        "createdAt": r["created_at"],
                    }
                )
            return out

    def undefined_or_str(v: Any) -> str:
        return str(v) if v else ""

    @application.post("/api/community/routines/{template_id}/star")
    def toggle_community_star(template_id: str, payload: CommunityStarCloneRequest) -> dict[str, Any]:
        with db_session() as conn:
            tpl = conn.execute("SELECT id, stars FROM community_routines WHERE id = ?", (template_id,)).fetchone()
            if tpl is None:
                raise HTTPException(status_code=404, detail="Community template not found")

            existing = conn.execute(
                "SELECT 1 FROM community_stars WHERE template_id = ? AND profile_id = ?",
                (template_id, payload.profile_id),
            ).fetchone()
            if existing:
                conn.execute(
                    "DELETE FROM community_stars WHERE template_id = ? AND profile_id = ?",
                    (template_id, payload.profile_id),
                )
                new_stars = max(0, int(tpl["stars"]) - 1)
                starred = False
            else:
                conn.execute(
                    "INSERT INTO community_stars (template_id, profile_id, created_at) VALUES (?, ?, ?)",
                    (template_id, payload.profile_id, utc_now_iso()),
                )
                new_stars = int(tpl["stars"]) + 1
                starred = True

            conn.execute("UPDATE community_routines SET stars = ? WHERE id = ?", (new_stars, template_id))
        return {"templateId": template_id, "starred": starred, "stars": new_stars}

    @application.post("/api/community/routines/{template_id}/clone")
    def clone_community_routine(template_id: str, payload: CommunityStarCloneRequest) -> dict[str, Any]:
        now_iso = utc_now_iso()
        with db_session() as conn:
            profile_row = get_profile_row(conn, payload.profile_id)
            if profile_row is None:
                raise HTTPException(status_code=404, detail="Profile not found")
            tpl = conn.execute("SELECT * FROM community_routines WHERE id = ?", (template_id,)).fetchone()
            if tpl is None:
                raise HTTPException(status_code=404, detail="Community template not found")

            # Return existing clone if already cloned for this learner to prevent messy duplicates
            existing_clone = conn.execute(
                "SELECT * FROM custom_routines WHERE profile_id = ? AND cloned_from_id = ?",
                (payload.profile_id, template_id),
            ).fetchone()
            if existing_clone is not None:
                return {"cloned": True, "alreadyExists": True, "routine": row_to_routine(existing_clone)}

            new_id = f"routine-clone-{uuid.uuid4().hex[:8]}"
            conn.execute(
                """
                INSERT INTO custom_routines (
                    id, profile_id, title_en, title_ar, description_en, description_ar,
                    cover_image_url, steps_json, source, cloned_from_id, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    new_id,
                    payload.profile_id,
                    tpl["title_en"],
                    tpl["title_ar"],
                    tpl["description_en"],
                    tpl["description_ar"],
                    tpl["cover_image_url"],
                    tpl["steps_json"],
                    f"community:{tpl['author_name']}",
                    template_id,
                    now_iso,
                ),
            )
            new_clones = int(tpl["clones"]) + 1
            conn.execute("UPDATE community_routines SET clones = ? WHERE id = ?", (new_clones, template_id))
            created_row = conn.execute("SELECT * FROM custom_routines WHERE id = ?", (new_id,)).fetchone()
        return {"cloned": True, "clones": new_clones, "routine": row_to_routine(created_row)}

    @application.post("/api/community/routines/publish")
    def publish_community_routine(payload: CommunityPublishRequest) -> dict[str, Any]:
        if len(payload.steps) < 1:
            raise HTTPException(status_code=400, detail="Routine must have at least 1 step")
        now_iso = utc_now_iso()
        new_id = f"community-user-{uuid.uuid4().hex[:8]}"
        clean_steps = []
        for idx, st in enumerate(payload.steps[:12], start=1):
            t_en = str(st.get("titleEn") or f"Step {idx}").strip()
            t_ar = str(st.get("titleAr") or t_en).strip()
            clean_steps.append(
                {
                    "id": str(st.get("id") or f"step-{idx}"),
                    "order": idx,
                    "titleEn": t_en,
                    "titleAr": t_ar,
                    "instructionEn": str(st.get("instructionEn") or t_en).strip(),
                    "instructionAr": str(st.get("instructionAr") or t_ar).strip(),
                    "imageUrl": str(st.get("imageUrl") or payload.cover_image_url).strip(),
                }
            )
        title_ar = payload.title_ar.strip() or payload.title_en.strip()
        desc_en = payload.description_en.strip() or payload.title_en.strip()
        desc_ar = payload.description_ar.strip() or title_ar
        with db_session() as conn:
            conn.execute(
                """
                INSERT INTO community_routines (
                    id, author_name, audience, vb_mapp_tag, title_en, title_ar,
                    description_en, description_ar, cover_image_url, video_url,
                    steps_json, stars, clones, verified, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, 0, 0, ?)
                """,
                (
                    new_id,
                    payload.author_name.strip() or "Maze Family Contributor",
                    payload.audience,
                    payload.vb_mapp_tag.strip() or "ADL Lvl 1-2",
                    payload.title_en.strip(),
                    title_ar,
                    desc_en,
                    desc_ar,
                    payload.cover_image_url.strip() or "/assets/photos/place-home.jpg",
                    payload.video_url.strip(),
                    json.dumps(clean_steps, ensure_ascii=False),
                    now_iso,
                ),
            )
        return {
            "published": True,
            "template": {
                "id": new_id,
                "authorName": payload.author_name.strip() or "Maze Family Contributor",
                "audience": payload.audience,
                "vbMappTag": payload.vb_mapp_tag.strip() or "ADL Lvl 1-2",
                "titleEn": payload.title_en.strip(),
                "titleAr": title_ar,
                "descriptionEn": desc_en,
                "descriptionAr": desc_ar,
                "coverImageUrl": payload.cover_image_url.strip() or "/assets/photos/place-home.jpg",
                "steps": clean_steps,
                "stars": 1,
                "clones": 0,
                "verified": False,
                "starredByMe": False,
                "createdAt": now_iso,
            },
        }

    @application.post("/api/ai/clinical-insights")
    async def ai_clinical_insights(
        payload: ClinicalInsightsRequest,
        x_gemini_key: str | None = Header(default=None),
        x_openai_key: str | None = Header(default=None),
    ) -> dict[str, Any]:
        with db_session() as conn:
            profile_row = get_profile_row(conn, payload.profile_id)
            if profile_row is None:
                raise HTTPException(status_code=404, detail="Profile not found")
            profile = row_to_profile(profile_row)
            analytics = compute_analytics(conn, payload.profile_id)
            db_settings = get_api_settings_map(conn)

        keys = resolve_provider_keys(db_settings, header_gemini=x_gemini_key, header_openai=x_openai_key, header_grok=None)
        return await generate_clinical_insights(profile, analytics, payload.language, keys)

    # ---- xAI Grok Realtime Speech-to-Speech, STT Speech Coach, Voice Cloning, & Social Stories ----

    @application.post("/api/voice/realtime-session")
    async def voice_realtime_session(
        payload: RealtimeSessionRequest,
        x_grok_key: str | None = Header(default=None),
        x_grok_voice: str | None = Header(default=None),
    ) -> dict[str, Any]:
        with db_session() as conn:
            db_settings = get_api_settings_map(conn)
        keys = resolve_provider_keys(db_settings, header_grok=x_grok_key, header_grok_voice=x_grok_voice)
        try:
            return await create_grok_realtime_session(
                api_key=keys.get("grok_api_key", ""),
                voice_id=payload.voice_id,
                lang=payload.lang,
                learner_name=payload.learner_name,
                age=payload.age,
                dialect=payload.dialect,
                mode=payload.mode,
                custom_grok_voice_id=keys.get("grok_voice_id") or None,
            )
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"Grok Realtime session failed: {exc}") from exc

    @application.get("/api/voice/custom")
    async def get_custom_voices(
        x_grok_key: str | None = Header(default=None),
    ) -> dict[str, Any]:
        with db_session() as conn:
            db_settings = get_api_settings_map(conn)
        keys = resolve_provider_keys(db_settings, header_grok=x_grok_key)
        voices = await list_grok_custom_voices(keys.get("grok_api_key", ""))
        return {"voices": voices}

    @application.post("/api/voice/clone")
    async def clone_parent_voice(
        name: str = Form(default="Mom / Dad Calm Voice"),
        language: Literal["en", "ar"] = Form(default="en"),
        profile_id: str | None = Form(default=None),
        file: UploadFile = File(...),
        x_grok_key: str | None = Header(default=None),
        x_elevenlabs_key: str | None = Header(default=None),
    ) -> dict[str, Any]:
        raw = await file.read()
        if len(raw) < 1024:
            raise HTTPException(status_code=400, detail="Voice sample is too short. Record at least 8-15 seconds.")
        if len(raw) > 25 * 1024 * 1024:
            raise HTTPException(status_code=413, detail="Voice sample exceeds 25 MB limit.")

        with db_session() as conn:
            db_settings = get_api_settings_map(conn)
        keys = resolve_provider_keys(
            db_settings,
            header_grok=x_grok_key,
            header_elevenlabs=x_elevenlabs_key,
        )

        cloned: dict[str, object] | None = None
        last_err = "No voice cloning API key configured"

        # 1. Try xAI Grok Custom Voices first if enabled on team
        if keys.get("grok_api_key"):
            try:
                cloned = await create_grok_custom_voice(
                    audio_bytes=raw,
                    filename=file.filename or "parent_voice.wav",
                    mime_type=file.content_type or "audio/wav",
                    name=name,
                    language=language,
                    api_key=keys.get("grok_api_key", ""),
                )
            except Exception as exc:
                last_err = str(exc)
                cloned = None

        # 2. Automatic fallback to ElevenLabs Creator Instant Voice Cloning (`POST /v1/voices/add`)
        if cloned is None and is_valid_elevenlabs_key(keys.get("elevenlabs_api_key", "")):
            try:
                cloned = await create_elevenlabs_custom_voice(
                    audio_bytes=raw,
                    filename=file.filename or "parent_voice.mp3",
                    mime_type=file.content_type or "audio/mpeg",
                    name=name,
                    language=language,
                    api_key=keys.get("elevenlabs_api_key", ""),
                )
            except Exception as exc:
                last_err = f"{last_err} | {exc}"
                cloned = None

        if cloned is None:
            raise HTTPException(status_code=502, detail=f"Voice cloning failed: {last_err}")

        vid = str(cloned.get("voice_id") or "").strip()
        used_provider = str(cloned.get("provider") or "elevenlabs")
        if vid:
            with db_session() as conn:
                if used_provider == "grok":
                    upsert_api_settings(conn, {"grok_voice_id": vid})
                else:
                    upsert_api_settings(conn, {"elevenlabs_voice_id": vid})
                if profile_id:
                    pr = get_profile_row(conn, profile_id)
                    if pr is not None:
                        try:
                            sp = json.loads(pr["sensory_profile_json"])
                        except Exception:
                            sp = {}
                        sp["voiceProvider"] = used_provider
                        if used_provider == "grok":
                            sp["voiceEn"] = vid
                            sp["voiceAr"] = vid
                            sp["grokCustomVoiceId"] = vid
                        else:
                            sp["elevenlabsCustomVoiceId"] = vid
                        sp["grokCustomVoiceName"] = str(cloned.get("name") or name)
                        conn.execute(
                            "UPDATE profiles SET sensory_profile_json = ?, updated_at = ? WHERE id = ?",
                            (json.dumps(sp), utc_now_iso(), profile_id),
                        )
        return dict(cloned)

    @application.delete("/api/voice/custom/{voice_id}")
    async def remove_custom_voice(
        voice_id: str,
        x_elevenlabs_key: str | None = Header(default=None),
    ) -> dict[str, bool]:
        with db_session() as conn:
            db_settings = get_api_settings_map(conn)
        keys = resolve_provider_keys(db_settings, header_elevenlabs=x_elevenlabs_key)
        deleted = await delete_elevenlabs_custom_voice(voice_id, keys.get("elevenlabs_api_key", ""))
        return {"deleted": deleted}

    @application.post("/api/speech/coach")
    async def speech_coach(
        target_display: str = Form(...),
        target_spoken: str = Form(default=""),
        lang: Literal["en", "ar"] = Form(default="en"),
        accepted_synonyms: str = Form(default=""),
        file: UploadFile = File(...),
        x_grok_key: str | None = Header(default=None),
        x_gemini_key: str | None = Header(default=None),
    ) -> dict[str, Any]:
        raw = await file.read()
        syn_list: list[str] = []
        if accepted_synonyms.strip():
            try:
                parsed = json.loads(accepted_synonyms)
                if isinstance(parsed, list):
                    syn_list = [str(x).strip() for x in parsed if str(x).strip()]
            except Exception:
                syn_list = [s.strip() for s in accepted_synonyms.split(",") if s.strip()]
        with db_session() as conn:
            db_settings = get_api_settings_map(conn)
        keys = resolve_provider_keys(db_settings, header_grok=x_grok_key, header_gemini=x_gemini_key)
        try:
            return await evaluate_child_speech(
                audio_bytes=raw,
                filename=file.filename or "speech.webm",
                mime_type=file.content_type or "audio/webm",
                target_display=target_display,
                target_spoken=target_spoken or target_display,
                lang=lang,
                keys=keys,
                accepted_synonyms=syn_list,
            )
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"Speech analysis unavailable: {exc}") from exc

    @application.post("/api/stories/generate")
    async def stories_generate(
        payload: GenerateStoryRequest,
        x_grok_key: str | None = Header(default=None),
        x_gemini_key: str | None = Header(default=None),
        x_openai_key: str | None = Header(default=None),
    ) -> dict[str, Any]:
        with db_session() as conn:
            db_settings = get_api_settings_map(conn)
        keys = resolve_provider_keys(
            db_settings,
            header_grok=x_grok_key,
            header_gemini=x_gemini_key,
            header_openai=x_openai_key,
        )
        return await generate_social_story(
            topic=payload.topic,
            learner_name=payload.learner_name,
            age=payload.age,
            lang=payload.language,
            dialect=payload.dialect,
            custom_photos=payload.custom_photos,
            keys=keys,
        )

    return application


app = create_app()
