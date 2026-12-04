"""Idempotent clinical ABA seed data for Noor Studio."""

from __future__ import annotations

import json
import os
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from db import (
    DEFAULT_SENSORY_PROFILE,
    db_session,
    hash_pin,
    init_db,
    normalize_sensory_profile,
)

MAZIN_PROFILE_ID = "profile-yousef"
YOUSEF_PROFILE_ID = MAZIN_PROFILE_ID
YOUSEF_DEFAULT_PIN = "1234"


def _fmt_iso(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _session_time(now_utc: datetime, days_ago: int, session_index: int) -> datetime:
    """Compute a deterministic timestamp guaranteed to fall on the exact target UTC calendar day."""
    target_date = now_utc.date() - timedelta(days=days_ago)
    day_start = datetime(target_date.year, target_date.month, target_date.day, 0, 10, 0, tzinfo=timezone.utc)
    if days_ago > 0:
        base_hour = 9 + session_index * 3
        return datetime(
            target_date.year,
            target_date.month,
            target_date.day,
            base_hour,
            15 + session_index * 7,
            0,
            tzinfo=timezone.utc,
        )

    # For today (days_ago == 0), anchor safely before now_utc while staying on today's UTC date.
    minutes_since_midnight = int((now_utc - day_start).total_seconds() // 60)
    if minutes_since_midnight >= 90:
        offsets = [75, 25, 10]
        chosen = offsets[min(session_index, len(offsets) - 1)]
        return now_utc - timedelta(minutes=chosen)
    return day_start + timedelta(minutes=session_index * 12)


# Plan of 7 days (days_ago 6 -> 0), 19 sessions, 85 discrete trials across all 10 domains.
# Each trial tuple: (domain, target_id, target_label, distractors, choice_count, prompt_level, latency_ms, lang)
_SEED_PLAN: list[dict[str, Any]] = [
    # ---------------- Day -6: 13 trials, 8 independent (61.5%) ----------------
    {
        "days_ago": 6,
        "session_idx": 0,
        "id": "sess-yousef-d6-vocab",
        "activity": "vocabulary",
        "stars": 5,
        "trials": [
            ("vocabulary", "car", "Car", ["bus"], 2, 0, 3420, "en"),
            ("vocabulary", "headphones", "Headphones", ["backpack"], 2, 0, 3580, "en"),
            ("vocabulary", "apple", "Apple", ["banana"], 2, 1, 4120, "en"),
            ("vocabulary", "train", "Train", ["airplane"], 2, 0, 3310, "en"),
            ("vocabulary", "sneakers", "Sneakers", ["hoodie"], 2, 0, 3490, "en"),
        ],
    },
    {
        "days_ago": 6,
        "session_idx": 1,
        "id": "sess-yousef-d6-spatial",
        "activity": "spatial",
        "stars": 4,
        "trials": [
            ("spatial", "spatial_on", "On the table", ["spatial_under"], 2, 0, 3690, "en"),
            ("spatial", "spatial_under", "Under the chair", ["spatial_on"], 2, 1, 3980, "en"),
            ("spatial", "spatial_inside", "Inside the bag", ["spatial_next_to"], 2, 2, 4160, "en"),
            ("spatial", "spatial_next_to", "Next to the lamp", ["spatial_inside"], 2, 3, 4190, "en"),
        ],
    },
    {
        "days_ago": 6,
        "session_idx": 2,
        "id": "sess-yousef-d6-aac",
        "activity": "aac",
        "stars": 5,
        "trials": [
            ("aac", "aac_water", "I want water", ["aac_juice", "aac_snack"], 3, 0, 3150, "en"),
            ("aac", "aac_break", "I want break", ["aac_help", "aac_more"], 3, 0, 3290, "en"),
            ("aac", "aac_headphones", "I want headphones", ["aac_tablet", "aac_book"], 3, 1, 3840, "en"),
            ("aac", "aac_sandwich", "I want sandwich", ["aac_apple", "aac_rice"], 3, 0, 3210, "en"),
        ],
    },
    # ---------------- Day -5: 11 trials, 7 independent (63.6%) ----------------
    {
        "days_ago": 5,
        "session_idx": 0,
        "id": "sess-yousef-d5-emotions",
        "activity": "emotions",
        "stars": 4,
        "trials": [
            ("emotions", "emotion_happy", "Happy", ["emotion_sad"], 2, 0, 3120, "en"),
            ("emotions", "emotion_calm", "Calm", ["emotion_angry"], 2, 0, 3260, "en"),
            ("emotions", "emotion_surprised", "Surprised", ["emotion_happy"], 2, 1, 3780, "en"),
            ("emotions", "emotion_tired", "Tired", ["emotion_calm"], 2, 3, 4050, "en"),
        ],
    },
    {
        "days_ago": 5,
        "session_idx": 1,
        "id": "sess-yousef-d5-matching",
        "activity": "matching",
        "stars": 5,
        "trials": [
            ("matching", "backpack", "Backpack", ["hoodie"], 2, 0, 2980, "en"),
            ("matching", "bicycle", "Bicycle", ["motorcycle"], 2, 0, 3090, "en"),
            ("matching", "smartphone", "Smartphone", ["laptop"], 2, 1, 3640, "en"),
            ("matching", "soccer_ball", "Soccer Ball", ["basketball"], 2, 0, 2940, "en"),
        ],
    },
    {
        "days_ago": 5,
        "session_idx": 2,
        "id": "sess-yousef-d5-shapes",
        "activity": "spatial",
        "stars": 4,
        "trials": [
            ("shapes", "shape_circle", "Circle (Clock)", ["shape_square"], 2, 0, 3190, "en"),
            ("shapes", "shape_square", "Square (Window)", ["shape_triangle"], 2, 0, 3310, "en"),
            ("shapes", "shape_triangle", "Triangle (Sign)", ["shape_rectangle"], 2, 2, 3920, "en"),
        ],
    },
    # ---------------- Day -4: 12 trials, 8 independent (66.7%) ----------------
    {
        "days_ago": 4,
        "session_idx": 0,
        "id": "sess-yousef-d4-counting",
        "activity": "counting",
        "stars": 5,
        "trials": [
            ("counting", "count_2", "Count 2 Apples", ["count_3"], 2, 0, 2790, "en"),
            ("counting", "count_3", "Count 3 Sneakers", ["count_4"], 2, 0, 2910, "en"),
            ("counting", "count_4", "Count 4 Cups", ["count_5"], 2, 1, 3490, "en"),
            ("counting", "count_5", "Count 5 Books", ["count_3"], 2, 0, 3040, "en"),
        ],
    },
    {
        "days_ago": 4,
        "session_idx": 1,
        "id": "sess-yousef-d4-money",
        "activity": "counting",
        "stars": 4,
        "trials": [
            ("money", "money_5", "5 Bill", ["money_10"], 2, 0, 2980, "en"),
            ("money", "money_10", "10 Bill", ["money_20"], 2, 0, 3120, "en"),
            ("money", "money_20", "20 Bill", ["money_50"], 2, 2, 3760, "en"),
        ],
    },
    {
        "days_ago": 4,
        "session_idx": 2,
        "id": "sess-yousef-d4-memory",
        "activity": "memory",
        "stars": 5,
        "trials": [
            ("memory", "dog", "Dog Pair", ["cat", "bird"], 3, 0, 2860, "en"),
            ("memory", "bus", "Bus Pair", ["train", "car"], 3, 0, 2950, "en"),
            ("memory", "pizza", "Pizza Pair", ["burger", "salad"], 3, 1, 3520, "en"),
            ("memory", "laptop", "Laptop Pair", ["smartphone", "wristwatch"], 3, 0, 3010, "en"),
            ("memory", "horse", "Horse Pair", ["lion", "elephant"], 3, 3, 3980, "en"),
        ],
    },
    # ---------------- Day -3: 12 trials, 9 independent (75.0%) ----------------
    {
        "days_ago": 3,
        "session_idx": 0,
        "id": "sess-yousef-d3-vocab",
        "activity": "vocabulary",
        "stars": 5,
        "trials": [
            ("vocabulary", "water_bottle", "زجاجة ماء", ["orange_juice", "bread"], 3, 0, 2640, "ar"),
            ("vocabulary", "basketball", "كرة السلة", ["soccer_ball", "backpack"], 3, 0, 2580, "ar"),
            ("vocabulary", "sunglasses", "نظارة شمسية", ["wristwatch", "hoodie"], 3, 1, 3290, "ar"),
            ("vocabulary", "airplane", "طائرة", ["boat", "truck"], 3, 0, 2490, "ar"),
        ],
    },
    {
        "days_ago": 3,
        "session_idx": 1,
        "id": "sess-yousef-d3-routines",
        "activity": "routines",
        "stars": 5,
        "trials": [
            ("routines", "wash_hands_1", "Wet Hands", ["brush_teeth_1"], 2, 0, 2480, "en"),
            ("routines", "wash_hands_2", "Use Soap", ["brush_teeth_2"], 2, 0, 2530, "en"),
            ("routines", "wash_hands_3", "Rinse Clean", ["pack_bag_1"], 2, 1, 3180, "en"),
            ("routines", "wash_hands_4", "Dry With Towel", ["pack_bag_2"], 2, 0, 2440, "en"),
        ],
    },
    {
        "days_ago": 3,
        "session_idx": 2,
        "id": "sess-yousef-d3-emotions",
        "activity": "emotions",
        "stars": 5,
        "trials": [
            ("emotions", "emotion_happy", "Happy", ["emotion_angry", "emotion_sad"], 3, 0, 2520, "en"),
            ("emotions", "emotion_sad", "Sad", ["emotion_happy", "emotion_calm"], 3, 0, 2690, "en"),
            ("emotions", "emotion_angry", "Angry", ["emotion_tired", "emotion_calm"], 3, 2, 3420, "en"),
            ("emotions", "emotion_calm", "Calm", ["emotion_surprised", "emotion_sad"], 3, 0, 2610, "en"),
        ],
    },
    # ---------------- Day -2: 12 trials, 9 independent (75.0%) ----------------
    {
        "days_ago": 2,
        "session_idx": 0,
        "id": "sess-yousef-d2-matching",
        "activity": "matching",
        "stars": 5,
        "trials": [
            ("matching", "car", "Car (Real-World Match)", ["truck", "bus"], 3, 0, 2320, "en"),
            ("matching", "dog", "Dog (Real-World Match)", ["cat", "horse"], 3, 0, 2280, "en"),
            ("matching", "headphones", "Headphones (Real-World)", ["smartphone", "laptop"], 3, 0, 2410, "en"),
            ("matching", "apple", "Apple (Category Match)", ["bread", "rice"], 3, 1, 3140, "en"),
            ("matching", "chair", "Chair (Real-World Match)", ["table", "bed"], 3, 0, 2370, "en"),
            ("matching", "sneakers", "Sneakers (Real-World)", ["hoodie", "backpack"], 3, 0, 2260, "en"),
        ],
    },
    {
        "days_ago": 2,
        "session_idx": 1,
        "id": "sess-yousef-d2-spatial",
        "activity": "spatial",
        "stars": 4,
        "trials": [
            ("spatial", "spatial_on", "On the shelf", ["spatial_under", "spatial_inside"], 3, 0, 2590, "en"),
            ("spatial", "spatial_inside", "Inside the box", ["spatial_on", "spatial_next_to"], 3, 0, 2680, "en"),
            ("spatial", "spatial_under", "Under the desk", ["spatial_next_to", "spatial_on"], 3, 2, 3360, "en"),
            ("shapes", "shape_rectangle", "Rectangle (Book)", ["shape_circle", "shape_oval"], 3, 0, 2490, "en"),
            ("shapes", "shape_star", "Star (Tile)", ["shape_triangle", "shape_square"], 3, 1, 3120, "en"),
            ("shapes", "shape_oval", "Oval (Rug)", ["shape_circle", "shape_rectangle"], 3, 0, 2560, "en"),
        ],
    },
    # ---------------- Day -1: 12 trials, 10 independent (83.3%) ----------------
    {
        "days_ago": 1,
        "session_idx": 0,
        "id": "sess-yousef-d1-counting",
        "activity": "counting",
        "stars": 5,
        "trials": [
            ("counting", "count_3", "Count 3 Balls", ["count_2", "count_4"], 3, 0, 2190, "en"),
            ("counting", "count_4", "Count 4 Bottles", ["count_3", "count_5"], 3, 0, 2240, "en"),
            ("counting", "count_5", "Count 5 Snacks", ["count_4", "count_6"], 3, 0, 2380, "en"),
            ("counting", "count_6", "Count 6 Pencils", ["count_5", "count_4"], 3, 1, 2940, "en"),
            ("money", "money_1", "1 Coin", ["money_5", "money_10"], 3, 0, 2290, "en"),
            ("money", "money_10", "10 Bill", ["money_5", "money_20"], 3, 0, 2310, "en"),
            ("money", "money_50", "50 Bill", ["money_20", "money_100"], 3, 2, 3190, "en"),
        ],
    },
    {
        "days_ago": 1,
        "session_idx": 1,
        "id": "sess-yousef-d1-aac",
        "activity": "aac",
        "stars": 5,
        "trials": [
            ("aac", "aac_more_music", "أريد المزيد موسيقى", ["aac_water", "aac_break"], 3, 0, 2120, "ar"),
            ("aac", "aac_help", "أحتاج مساعدة", ["aac_finished", "aac_yes"], 3, 0, 2060, "ar"),
            ("aac", "aac_finished", "انتهيت", ["aac_more", "aac_no"], 3, 0, 1980, "ar"),
        ],
    },
    {
        "days_ago": 1,
        "session_idx": 2,
        "id": "sess-yousef-d1-memory",
        "activity": "memory",
        "stars": 5,
        "trials": [
            ("memory", "turtle", "Turtle Pair", ["fish", "bird"], 3, 0, 2210, "en"),
            ("memory", "backpack", "Backpack Pair", ["hoodie", "sneakers"], 3, 0, 2150, "en"),
        ],
    },
    # ---------------- Day 0 (TODAY): 13 trials, 11 independent (84.6%) ----------------
    # Exactly 2 completed activities today: vocabulary and routines.
    {
        "days_ago": 0,
        "session_idx": 0,
        "id": "sess-yousef-d0-vocab",
        "activity": "vocabulary",
        "stars": 5,
        "trials": [
            ("vocabulary", "headphones", "Headphones", ["wristwatch", "sunglasses"], 3, 0, 1960, "en"),
            ("vocabulary", "backpack", "Backpack", ["hoodie", "sneakers"], 3, 0, 1890, "en"),
            ("vocabulary", "bus", "Bus", ["train", "truck"], 3, 0, 2040, "en"),
            ("vocabulary", "sandwich", "Sandwich", ["pizza", "burger"], 3, 0, 1980, "en"),
            ("vocabulary", "laptop", "Laptop", ["smartphone", "lamp"], 3, 1, 2680, "en"),
            ("vocabulary", "orange_juice", "Orange Juice", ["water_bottle", "cup"], 3, 0, 1920, "en"),
            ("vocabulary", "bicycle", "Bicycle", ["car", "boat"], 3, 0, 1840, "en"),
        ],
    },
    {
        "days_ago": 0,
        "session_idx": 1,
        "id": "sess-yousef-d0-routines",
        "activity": "routines",
        "stars": 5,
        "trials": [
            ("routines", "brush_teeth_1", "Apply Toothpaste", ["wash_hands_2"], 2, 0, 1910, "en"),
            ("routines", "brush_teeth_2", "Brush Top & Bottom", ["wash_hands_3"], 2, 0, 2020, "en"),
            ("routines", "brush_teeth_3", "Rinse Mouth", ["pack_bag_1"], 2, 0, 1880, "en"),
            ("routines", "pack_bag_1", "Check Notebook", ["pack_bag_2"], 2, 0, 2090, "en"),
            ("routines", "pack_bag_2", "Pack Water Bottle", ["prepare_snack_1"], 2, 1, 2640, "en"),
            ("routines", "pack_bag_3", "Zip Backpack", ["get_dressed_1"], 2, 0, 1860, "en"),
        ],
    },
]


def seed_if_empty(db_path: Path | None = None) -> bool:
    """Seed Mazin's default profile and 7-day ABA history if profiles table is empty.

    Returns True if seeding was performed, False if data already existed.
    """
    init_db(db_path)

    with db_session(db_path) as conn:
        existing = conn.execute("SELECT COUNT(*) AS cnt FROM profiles").fetchone()
        if existing and int(existing["cnt"]) > 0:
            return False

        now_utc = datetime.now(timezone.utc)
        created_dt = now_utc - timedelta(days=7)
        sensory = normalize_sensory_profile(DEFAULT_SENSORY_PROFILE)

        conn.execute(
            """
            INSERT INTO profiles (
                id, name, age, developmental_note, avatar_url,
                pin_hash, sensory_profile_json, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                MAZIN_PROFILE_ID,
                "Mazin",
                13,
                (
                    "Age 13, developmental level ~3-4 yrs. Strong visual learner who thrives "
                    "on real photography, predictable schedules, and calm errorless pacing."
                ),
                None,
                hash_pin(YOUSEF_DEFAULT_PIN),
                json.dumps(sensory),
                _fmt_iso(created_dt),
                _fmt_iso(now_utc),
            ),
        )

        # Only seed synthetic 85-trial demo telemetry when explicitly requested by the test suite
        if os.environ.get("NOOR_SEED_DEMO_TRIALS") != "1":
            return True

        trial_counter = 0
        for sess in _SEED_PLAN:
            started_dt = _session_time(now_utc, sess["days_ago"], sess["session_idx"])
            trials = sess["trials"]
            independent_count = sum(1 for t in trials if t[5] == 0)
            ended_dt = started_dt + timedelta(seconds=max(45, len(trials) * 18))

            conn.execute(
                """
                INSERT INTO sessions (
                    id, profile_id, activity, started_at, ended_at,
                    trials_count, independent_count, stars_earned, completed
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    sess["id"],
                    YOUSEF_PROFILE_ID,
                    sess["activity"],
                    _fmt_iso(started_dt),
                    _fmt_iso(ended_dt),
                    len(trials),
                    independent_count,
                    sess["stars"],
                    1,
                ),
            )

            for idx, item in enumerate(trials):
                trial_counter += 1
                (
                    domain,
                    target_id,
                    target_label,
                    distractors,
                    choice_count,
                    prompt_level,
                    latency_ms,
                    lang,
                ) = item
                first_try_correct = 1 if prompt_level == 0 else 0
                wrong_attempts = int(prompt_level)
                trial_dt = started_dt + timedelta(seconds=(idx + 1) * 15)
                client_trial_id = f"seed-yousef-t{trial_counter:03d}"

                conn.execute(
                    """
                    INSERT INTO trials (
                        client_trial_id, profile_id, session_id, activity, domain,
                        target_id, target_label, distractor_ids_json, choice_count,
                        first_try_correct, completed, prompt_level, wrong_attempts,
                        latency_ms, language, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        client_trial_id,
                        YOUSEF_PROFILE_ID,
                        sess["id"],
                        sess["activity"],
                        domain,
                        target_id,
                        target_label,
                        json.dumps(distractors),
                        choice_count,
                        first_try_correct,
                        1,
                        prompt_level,
                        wrong_attempts,
                        latency_ms,
                        lang,
                        _fmt_iso(trial_dt),
                    ),
                )

        return True


if __name__ == "__main__":
    seeded = seed_if_empty()
    print(f"Seed executed: {seeded}")
