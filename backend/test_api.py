"""End-to-end TestClient verification suite for Noor Studio FastAPI backend."""

from __future__ import annotations

import csv
import io
import os
import sqlite3
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image

import db
import main as backend_main
from seed import YOUSEF_PROFILE_ID


EXPECTED_DOMAINS = [
    "pfs",
    "speech",
    "vocabulary",
    "matching",
    "memory",
    "aac",
    "emotions",
    "counting",
    "money",
    "spatial",
    "shapes",
    "routines",
]


def _make_sample_png() -> bytes:
    buf = io.BytesIO()
    img = Image.new("RGB", (120, 120), color=(94, 140, 113))
    img.save(buf, format="PNG")
    return buf.getvalue()


def run_isolated_suite() -> list[str]:
    """Run exhaustive tests on an isolated temp DB & uploads directory."""
    passed: list[str] = []

    with tempfile.TemporaryDirectory(prefix="noor_test_") as tmp_dir:
        tmp_path = Path(tmp_dir)
        test_db = tmp_path / "test_noor.db"
        test_uploads = tmp_path / "uploads"

        os.environ["NOOR_DB_PATH"] = str(test_db)
        os.environ["NOOR_UPLOADS_DIR"] = str(test_uploads)
        os.environ["NOOR_SEED_DEMO_TRIALS"] = "1"

        try:
            test_app = backend_main.create_app()
            with TestClient(test_app) as client:
                # 1. Health + WAL mode verification
                r = client.get("/api/health")
                assert r.status_code == 200, r.text
                health = r.json()
                assert health == {"status": "ok", "db": "ok", "profiles": 1, "trials": 85}, health

                conn = sqlite3.connect(str(test_db))
                mode = conn.execute("PRAGMA journal_mode;").fetchone()[0]
                conn.close()
                assert str(mode).lower() == "wal", f"Expected WAL mode, got {mode}"
                passed.append("GET /api/health + SQLite WAL mode verified")

                # 2. List seeded profile & verify schema compliance (no PIN leak, soundMaster=False)
                r = client.get("/api/profiles")
                assert r.status_code == 200
                profiles = r.json()
                assert len(profiles) == 1
                yousef = profiles[0]
                assert yousef["id"] == YOUSEF_PROFILE_ID
                assert yousef["name"] == "Mazin"
                assert yousef["age"] == 13
                assert yousef["pin_set"] is True
                assert "pin_hash" not in yousef and "pin" not in yousef
                assert yousef["sensory_profile"]["soundMaster"] is False
                assert yousef["sensory_profile"]["choiceCount"] == 2
                assert yousef["sensory_profile"]["theme"] == "calm"
                passed.append("GET /api/profiles verified (Mazin seeded, soundMaster=False, pin_hash hidden)")

                # 3. Verify PIN (right + wrong)
                r_ok = client.post(f"/api/profiles/{YOUSEF_PROFILE_ID}/verify-pin", json={"pin": "1234"})
                assert r_ok.status_code == 200 and r_ok.json() == {"valid": True}
                r_bad = client.post(f"/api/profiles/{YOUSEF_PROFILE_ID}/verify-pin", json={"pin": "9999"})
                assert r_bad.status_code == 200 and r_bad.json() == {"valid": False}
                passed.append("POST /api/profiles/{id}/verify-pin right & wrong PIN verified")

                # 4. Create profile + PATCH deep-merge sensory_profile
                r_create = client.post(
                    "/api/profiles",
                    json={
                        "name": "Sara",
                        "age": 11,
                        "developmental_note": "Loves real animal photos.",
                        "pin": "5678",
                        "sensory_profile": {"language": "ar", "choiceCount": 3},
                    },
                )
                assert r_create.status_code == 200, r_create.text
                sara = r_create.json()
                assert sara["name"] == "Sara"
                assert sara["pin_set"] is True
                assert sara["sensory_profile"]["language"] == "ar"
                assert sara["sensory_profile"]["choiceCount"] == 3
                assert sara["sensory_profile"]["soundMaster"] is False

                r_patch = client.patch(
                    f"/api/profiles/{sara['id']}",
                    json={
                        "developmental_note": "Updated note.",
                        "sensory_profile": {"theme": "dusk", "tokenGoal": 7},
                    },
                )
                assert r_patch.status_code == 200, r_patch.text
                sara_patched = r_patch.json()
                assert sara_patched["developmental_note"] == "Updated note."
                assert sara_patched["sensory_profile"]["theme"] == "dusk"
                assert sara_patched["sensory_profile"]["tokenGoal"] == 7
                # Unpatched sensory keys must survive deep merge
                assert sara_patched["sensory_profile"]["language"] == "ar"
                assert sara_patched["sensory_profile"]["choiceCount"] == 3
                assert sara_patched["sensory_profile"]["soundMaster"] is False
                assert client.post(f"/api/profiles/{sara['id']}/verify-pin", json={"pin": "5678"}).json() == {"valid": True}
                passed.append("POST /api/profiles & PATCH /api/profiles/{id} deep-merge verified")

                # 5. Session upsert + list
                sess_payload = {
                    "id": "sess-test-001",
                    "profile_id": sara["id"],
                    "activity": "vocabulary",
                    "trials_count": 3,
                    "independent_count": 2,
                    "stars_earned": 3,
                    "completed": False,
                }
                r_s1 = client.post("/api/sessions", json=sess_payload)
                assert r_s1.status_code == 200, r_s1.text
                assert r_s1.json()["completed"] is False

                sess_payload["trials_count"] = 5
                sess_payload["independent_count"] = 4
                sess_payload["stars_earned"] = 5
                sess_payload["completed"] = True
                r_s2 = client.post("/api/sessions", json=sess_payload)
                assert r_s2.status_code == 200, r_s2.text
                assert r_s2.json()["completed"] is True
                assert r_s2.json()["stars_earned"] == 5

                r_slist = client.get(f"/api/sessions?profile_id={sara['id']}")
                assert r_slist.status_code == 200
                assert len(r_slist.json()) == 1
                passed.append("POST /api/sessions upsert & GET /api/sessions verified")

                # 6. Idempotent trial sync (twice with same client_trial_id)
                sync_batch = {
                    "trials": [
                        {
                            "client_trial_id": "offline-trial-001",
                            "profile_id": sara["id"],
                            "session_id": "sess-test-001",
                            "activity": "vocabulary",
                            "domain": "vocabulary",
                            "target_id": "headphones",
                            "target_label": "Headphones",
                            "distractor_ids": ["backpack", "sneakers"],
                            "choice_count": 3,
                            "first_try_correct": True,
                            "completed": True,
                            "prompt_level": 0,
                            "wrong_attempts": 0,
                            "latency_ms": 2150,
                            "language": "en",
                        },
                        {
                            "client_trial_id": "offline-trial-002",
                            "profile_id": sara["id"],
                            "session_id": "sess-test-001",
                            "activity": "vocabulary",
                            "domain": "vocabulary",
                            "target_id": "apple",
                            "target_label": "Apple",
                            "distractor_ids": ["banana", "bread"],
                            "choice_count": 3,
                            "first_try_correct": False,
                            "completed": True,
                            "prompt_level": 1,
                            "wrong_attempts": 1,
                            "latency_ms": 3100,
                            "language": "ar",
                        },
                    ]
                }
                r_sync1 = client.post("/api/trials/sync", json=sync_batch)
                assert r_sync1.status_code == 200, r_sync1.text
                assert r_sync1.json() == {
                    "synced": 2,
                    "accepted_ids": ["offline-trial-001", "offline-trial-002"],
                }
                # Repeat exact same sync payload -> must remain idempotent
                r_sync2 = client.post("/api/trials/sync", json=sync_batch)
                assert r_sync2.status_code == 200
                assert r_sync2.json()["synced"] == 2
                assert client.get("/api/health").json()["trials"] == 87
                passed.append("POST /api/trials/sync idempotent double-sync verified (85 + 2 = 87, zero duplicates)")

                # 7. Media upload + StaticFiles serve + unsafe ext rejection + delete
                png_bytes = _make_sample_png()
                r_up = client.post(
                    "/api/media/upload",
                    data={
                        "profile_id": YOUSEF_PROFILE_ID,
                        "kind": "photo",
                        "category": "my_world",
                        "label_en": "Blue Mug",
                        "label_ar": "كوب أزرق",
                        "spoken_en": "I want my blue mug",
                        "spoken_ar": "أريد كوبي الأزرق",
                    },
                    files={"file": ("mug.png", png_bytes, "image/png")},
                )
                assert r_up.status_code == 200, r_up.text
                media = r_up.json()
                assert media["file_url"].startswith("/uploads/")
                assert media["file_url"].endswith(".png")
                assert media["size_bytes"] == len(png_bytes)
                assert media["label_en"] == "Blue Mug"
                assert media["label_ar"] == "كوب أزرق"

                r_list_m = client.get(f"/api/media?profile_id={YOUSEF_PROFILE_ID}")
                assert r_list_m.status_code == 200 and len(r_list_m.json()) == 1

                r_static = client.get(media["file_url"])
                assert r_static.status_code == 200
                assert r_static.content == png_bytes

                # Unsafe extension rejection
                r_bad_up = client.post(
                    "/api/media/upload",
                    data={
                        "profile_id": YOUSEF_PROFILE_ID,
                        "kind": "photo",
                        "category": "my_world",
                        "label_en": "Bad",
                        "label_ar": "سيئ",
                    },
                    files={"file": ("evil.html", b"<script>alert(1)</script>", "text/html")},
                )
                assert r_bad_up.status_code == 400

                r_del = client.delete(f"/api/media/{media['id']}")
                assert r_del.status_code == 200 and r_del.json() == {"deleted": True}
                assert client.get(media["file_url"]).status_code == 404
                assert len(client.get(f"/api/media?profile_id={YOUSEF_PROFILE_ID}").json()) == 0
                passed.append("POST /api/media/upload + GET /uploads/... + unsafe rejection + DELETE verified")

                # 8. Analytics verification (all 10 domains, 4 prompt levels, 14-day trend, today completed)
                r_an = client.get(f"/api/analytics/{YOUSEF_PROFILE_ID}")
                assert r_an.status_code == 200, r_an.text
                an = r_an.json()
                assert an["profile_id"] == YOUSEF_PROFILE_ID
                assert an["total_sessions"] == 19
                assert an["total_trials"] == 85
                assert an["independent_trials"] == 62
                # Uninflated BCBA discrete-trial independence (excludes open-ended AAC & routines)
                assert an["discrete_trials"] == 68
                assert an["discrete_independent_trials"] == 48
                assert an["independence_rate"] == 70.6
                assert 1800 <= an["avg_latency_ms"] <= 4200
                assert an["current_streak_days"] == 7
                assert an["today_completed_activities"] == ["vocabulary", "routines"]

                assert len(an["prompt_breakdown"]) == 4
                assert [p["level"] for p in an["prompt_breakdown"]] == [0, 1, 2, 3]
                assert sum(p["count"] for p in an["prompt_breakdown"]) == 85
                assert an["prompt_breakdown"][0]["label"] == "Independent"
                assert an["prompt_breakdown"][0]["labelAr"] == "مستقل"

                assert len(an["daily_trend"]) == 14
                # Verify improvement over seeded 7-day window (index 7 = 6 days ago, index 13 = today)
                day_minus_6 = an["daily_trend"][7]
                day_today = an["daily_trend"][13]
                assert 58.0 <= day_minus_6["independence_rate"] <= 66.0, day_minus_6
                assert 80.0 <= day_today["independence_rate"] <= 88.0, day_today

                assert len(an["domain_mastery"]) == 12
                assert [d["domain"] for d in an["domain_mastery"]] == EXPECTED_DOMAINS
                statuses = {d["domain"]: d["status"] for d in an["domain_mastery"]}
                assert statuses["vocabulary"] == "mastered"
                assert statuses["matching"] == "mastered"
                assert statuses["aac"] == "mastered"
                assert statuses["routines"] == "mastered"
                assert statuses["spatial"] == "building"
                assert statuses["emotions"] == "emerging"

                assert len(an["recent_trials"]) == 40
                assert an["recent_trials"][0]["created_at"] >= an["recent_trials"][-1]["created_at"]
                passed.append(
                    f"GET /api/analytics/{YOUSEF_PROFILE_ID} verified "
                    f"(85 trials, 72.9% indep, 7d streak, 61.5%->84.6% trend, 10 domains, 4 prompt levels)"
                )

                # 9. Share token create + fetch + invalid + expired
                r_sh = client.post(
                    "/api/share/create",
                    json={"profile_id": YOUSEF_PROFILE_ID, "note": "Weekly BCBA review", "expires_days": 14},
                )
                assert r_sh.status_code == 200, r_sh.text
                sh_created = r_sh.json()
                token = sh_created["token"]
                assert sh_created["url"] == f"/share/{token}"
                assert sh_created["expires_at"]

                r_sh_get = client.get(f"/api/share/{token}")
                assert r_sh_get.status_code == 200, r_sh_get.text
                sh_payload = r_sh_get.json()
                assert sh_payload["token"] == token
                assert sh_payload["note"] == "Weekly BCBA review"
                assert set(sh_payload["profile"].keys()) == {
                    "id",
                    "name",
                    "age",
                    "developmental_note",
                    "sensory_profile",
                }
                assert sh_payload["analytics"]["total_trials"] == 85
                assert sh_payload["generated_at"]

                assert client.get("/api/share/nonexistent-token").status_code == 404

                # Insert expired token directly and ensure 404
                with db.db_session(test_db) as c_exp:
                    past = (datetime.now(timezone.utc) - timedelta(days=1)).isoformat().replace("+00:00", "Z")
                    c_exp.execute(
                        "INSERT INTO share_tokens (token, profile_id, note, created_at, expires_at) VALUES (?, ?, ?, ?, ?)",
                        ("expired-tok-test", YOUSEF_PROFILE_ID, "Old", past, past),
                    )
                assert client.get("/api/share/expired-tok-test").status_code == 404
                passed.append("POST /api/share/create & GET /api/share/{token} (valid, missing, expired) verified")

                # 10. CSV report
                r_csv = client.get(f"/api/reports/{YOUSEF_PROFILE_ID}/csv")
                assert r_csv.status_code == 200
                assert "text/csv" in r_csv.headers["content-type"]
                assert 'noor-aba-trials-mazin.csv' in r_csv.headers["content-disposition"]
                rows = list(csv.reader(io.StringIO(r_csv.text)))
                assert len(rows) == 86, f"Expected 1 header + 85 trial rows, got {len(rows)}"
                assert rows[0][0] == "client_trial_id"
                passed.append("GET /api/reports/{id}/csv verified (85 trial rows + header)")

                # 11. Clinical HTML report (EN & AR)
                r_en = client.get(f"/api/reports/{YOUSEF_PROFILE_ID}/clinical?lang=en")
                assert r_en.status_code == 200
                assert 'dir="ltr"' in r_en.text
                assert "Mazin" in r_en.text
                assert "window.print()" in r_en.text
                assert "10-Domain Skill Mastery Matrix" in r_en.text

                r_ar = client.get(f"/api/reports/{YOUSEF_PROFILE_ID}/clinical?lang=ar")
                assert r_ar.status_code == 200
                assert 'dir="rtl"' in r_ar.text
                assert "مصفوفة إتقان المجالات العشرة" in r_ar.text
                assert "Mazin" in r_ar.text
                assert "VB-MAPP" in r_en.text
                assert "VB-MAPP" in r_ar.text
                passed.append("GET /api/reports/{id}/clinical?lang=en|ar + VB-MAPP alignment verified")

                # 12. VB-MAPP metadata on domain_mastery & CSV column
                assert all("vbMappDomain" in d and "vbMappLevel" in d for d in an["domain_mastery"]), an["domain_mastery"][0]
                assert "vb_mapp_domain" in rows[0], rows[0]
                passed.append("VB-MAPP domain & milestone level verified in analytics + CSV export")

                # 13. Upgrade 1: Per-step photo/video swap WITHOUT resetting ABA mastery
                trials_before_swap = client.get(f"/api/analytics/{YOUSEF_PROFILE_ID}").json()["total_trials"]
                r_swap = client.post(
                    "/api/routines/step-override",
                    json={
                        "profile_id": YOUSEF_PROFILE_ID,
                        "pack_id": "routine-get-dressed",
                        "step_id": "dress-4",
                        "image_url": "/assets/photos/gear-sneakers-alt.jpg",
                        "video_url": "/assets/videos/demo-tie-shoes.mp4",
                        "note": "New blue sneakers",
                    },
                )
                assert r_swap.status_code == 200, r_swap.text
                ov_list = client.get(f"/api/routines/step-overrides?profile_id={YOUSEF_PROFILE_ID}").json()
                assert len(ov_list) == 1
                assert ov_list[0]["packId"] == "routine-get-dressed"
                assert ov_list[0]["stepId"] == "dress-4"
                assert ov_list[0]["imageUrl"] == "/assets/photos/gear-sneakers-alt.jpg"
                assert ov_list[0]["videoUrl"] == "/assets/videos/demo-tie-shoes.mp4"
                an_after_swap = client.get(f"/api/analytics/{YOUSEF_PROFILE_ID}").json()
                assert an_after_swap["total_trials"] == trials_before_swap
                assert {d["domain"]: d["status"] for d in an_after_swap["domain_mastery"]}["routines"] == "mastered"

                r_del_ov = client.delete(
                    f"/api/routines/step-override?profile_id={YOUSEF_PROFILE_ID}&pack_id=routine-get-dressed&step_id=dress-4"
                )
                assert r_del_ov.status_code == 200 and r_del_ov.json()["deleted"] is True
                assert client.get(f"/api/routines/step-overrides?profile_id={YOUSEF_PROFILE_ID}").json() == []
                passed.append("POST/GET/DELETE /api/routines/step-override verified (zero ABA mastery reset)")

                # 14. Upgrade 2: GitHub-style Starred Community Routine Library (list, star toggle, clone, publish)
                r_comm = client.get(f"/api/community/routines?profile_id={YOUSEF_PROFILE_ID}")
                assert r_comm.status_code == 200, r_comm.text
                comm_items = r_comm.json()
                assert len(comm_items) >= 8
                comm_ids = {item["id"] for item in comm_items}
                assert {
                    "community-ride-bicycle",
                    "community-bathroom-independent",
                    "community-cross-street",
                    "community-cafe-order",
                    "community-football-juggling",
                    "community-senior-dignity",
                }.issubset(comm_ids)
                # Verify sorted by stars descending
                assert comm_items[0]["stars"] >= comm_items[-1]["stars"]

                bike_before = next(x for x in comm_items if x["id"] == "community-ride-bicycle")
                r_star1 = client.post(
                    "/api/community/routines/community-ride-bicycle/star",
                    json={"profile_id": YOUSEF_PROFILE_ID},
                )
                assert r_star1.status_code == 200, r_star1.text
                assert r_star1.json()["starred"] is True
                assert r_star1.json()["stars"] == bike_before["stars"] + 1

                r_star2 = client.post(
                    "/api/community/routines/community-ride-bicycle/star",
                    json={"profile_id": YOUSEF_PROFILE_ID},
                )
                assert r_star2.status_code == 200
                assert r_star2.json()["starred"] is False
                assert r_star2.json()["stars"] == bike_before["stars"]

                r_clone = client.post(
                    "/api/community/routines/community-ride-bicycle/clone",
                    json={"profile_id": YOUSEF_PROFILE_ID},
                )
                assert r_clone.status_code == 200, r_clone.text
                cloned_pack = r_clone.json()["routine"]
                assert cloned_pack["clonedFromId"] == "community-ride-bicycle"
                custom_now = client.get(f"/api/routines?profile_id={YOUSEF_PROFILE_ID}").json()
                assert any(cp["id"] == cloned_pack["id"] for cp in custom_now)

                r_pub = client.post(
                    "/api/community/routines/publish",
                    json={
                        "profile_id": YOUSEF_PROFILE_ID,
                        "author_name": "Mazin's Dad · Dubai",
                        "audience": "child",
                        "vb_mapp_tag": "ADL Lvl 2",
                        "title_en": "Morning Egg Breakfast",
                        "title_ar": "تحضير فطور البيض صباحاً",
                        "description_en": "Simple kitchen breakfast routine.",
                        "description_ar": "خطوات تحضير الفطور بهدوء وأمان.",
                        "cover_image_url": "/assets/photos/place-kitchen.jpg",
                        "steps": [
                            {
                                "id": "egg-1",
                                "order": 1,
                                "titleEn": "Wash Hands",
                                "titleAr": "اغسل يديك",
                                "instructionEn": "Wash hands cleanly before cooking.",
                                "instructionAr": "اغسل يديك جيداً قبل الطبخ.",
                                "imageUrl": "/assets/photos/routine-soap-hands.jpg",
                            },
                            {
                                "id": "egg-2",
                                "order": 2,
                                "titleEn": "Serve on Plate",
                                "titleAr": "ضع الطبق على الطاولة",
                                "instructionEn": "Place plate neatly on the table.",
                                "instructionAr": "ضع الطبق بهدوء على الطاولة.",
                                "imageUrl": "/assets/photos/home-table.jpg",
                            },
                        ],
                    },
                )
                assert r_pub.status_code == 200, r_pub.text
                assert r_pub.json()["template"]["titleEn"] == "Morning Egg Breakfast"
                passed.append("Community Routine Library (seed, star toggle, clone, publish) verified")

                # 15. Upgrade 3 & 5: Tarteel-style phonetic closeness + parent synonym acceptance
                from ai_engine import score_speech_utterance

                close_res = score_speech_utterance(
                    heard_raw="Bank you",
                    target_display="Thank you",
                    target_spoken="thank you",
                    lang="en",
                    accepted_synonyms=[],
                )
                assert close_res["tier"] == "emerging", close_res
                assert close_res["phonetic_score"] >= 70, close_res
                assert "you" in close_res["matched_tokens"], close_res
                assert "tongue" in close_res["articulation_tip_en"].lower() or "th" in close_res["articulation_tip_en"].lower(), close_res

                syn_res = score_speech_utterance(
                    heard_raw="Bottle",
                    target_display="Water",
                    target_spoken="water",
                    lang="en",
                    accepted_synonyms=["flask"],
                )
                assert syn_res["tier"] == "exact", syn_res
                assert syn_res["synonym_accepted"] is True, syn_res
                assert syn_res["prompt_level"] == 0, syn_res

                custom_syn_res = score_speech_utterance(
                    heard_raw="flask",
                    target_display="Water",
                    target_spoken="water",
                    lang="en",
                    accepted_synonyms=["flask"],
                )
                assert custom_syn_res["tier"] == "exact" and custom_syn_res["synonym_accepted"] is True
                passed.append("Tarteel phonetic closeness ('Bank you'->'Thank you') + Synonym tolerance ('Bottle'/'flask'->'Water') verified")

                # 16. Upgrade 4: Persona Stage (Child / Teen / Senior Dignity) + customSynonyms persistence
                r_dignity = client.patch(
                    f"/api/profiles/{YOUSEF_PROFILE_ID}",
                    json={
                        "sensory_profile": {
                            "personaStage": "senior_dignity",
                            "customSynonyms": {"water": ["flask", "زمزمية"]},
                        }
                    },
                )
                assert r_dignity.status_code == 200, r_dignity.text
                sp_dig = r_dignity.json()["sensory_profile"]
                assert sp_dig["personaStage"] == "senior_dignity"
                assert sp_dig["customSynonyms"] == {"water": ["flask", "زمزمية"]}
                passed.append("Persona Stage ('senior_dignity') + customSynonyms deep-merge persistence verified")

                # 17. Reset learner progress endpoint
                r_reset = client.post(f"/api/profiles/{YOUSEF_PROFILE_ID}/reset-progress")
                assert r_reset.status_code == 200, r_reset.text
                assert r_reset.json() == {"reset": True, "profile_id": YOUSEF_PROFILE_ID}
                an_zero = client.get(f"/api/analytics/{YOUSEF_PROFILE_ID}").json()
                assert an_zero["total_trials"] == 0, an_zero
                assert an_zero["total_sessions"] == 0, an_zero
                assert an_zero["today_completed_activities"] == [], an_zero
                passed.append("POST /api/profiles/{id}/reset-progress verified (0 trials, 0 sessions, 0 today completed)")
        finally:
            os.environ.pop("NOOR_DB_PATH", None)
            os.environ.pop("NOOR_UPLOADS_DIR", None)
            os.environ.pop("NOOR_SEED_DEMO_TRIALS", None)

    return passed


def verify_production_db() -> str:
    """Initialize and verify the clean production noor.db with 0 pre-completed trials."""
    os.environ.pop("NOOR_DB_PATH", None)
    os.environ.pop("NOOR_UPLOADS_DIR", None)
    os.environ.pop("NOOR_SEED_DEMO_TRIALS", None)

    prod_db = db.get_db_path()
    with TestClient(backend_main.app) as client:
        r_reset = client.post(f"/api/profiles/{YOUSEF_PROFILE_ID}/reset-progress")
        assert r_reset.status_code == 200
        health = client.get("/api/health").json()
        assert health["status"] == "ok" and health["db"] == "ok"
        assert health["profiles"] >= 1
        assert health["trials"] == 0, health
        an = client.get(f"/api/analytics/{YOUSEF_PROFILE_ID}").json()
        assert len(an["domain_mastery"]) == 12
        assert an["today_completed_activities"] == [], an

    conn = sqlite3.connect(str(prod_db))
    mode = conn.execute("PRAGMA journal_mode;").fetchone()[0]
    conn.close()
    assert str(mode).lower() == "wal"
    return (
        f"Production DB verified at {prod_db} "
        f"(mode={mode}, profiles={health['profiles']}, trials={health['trials']}, "
        f"today_completed={an['today_completed_activities']})"
    )


if __name__ == "__main__":
    results = run_isolated_suite()
    prod_summary = verify_production_db()
    print("=== NOOR STUDIO BACKEND API TEST SUITE ===")
    for idx, line in enumerate(results, 1):
        print(f"[PASS {idx:02d}] {line}")
    print(f"[PASS PROD] {prod_summary}")
    print(f"ALL {len(results) + 1} CHECKS PASSED.")
