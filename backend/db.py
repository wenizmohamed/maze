"""SQLite WAL database layer for Noor Studio backend."""

from __future__ import annotations

import copy
import hashlib
import hmac
import json
import os
import secrets
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_DB_PATH = BASE_DIR / "noor.db"
UPLOADS_DIR = BASE_DIR / "uploads"

PIN_HASH_ITERATIONS = 120_000

DEFAULT_SENSORY_PROFILE: dict[str, Any] = {
    "language": "en",
    "theme": "calm",
    "motion": "gentle",
    "soundMaster": False,
    "speechEnabled": True,
    "effectsEnabled": True,
    "praiseEnabled": True,
    "speechRate": 0.9,
    "voiceProvider": "grok",
    "voiceEn": "eve",
    "voiceAr": "eve",
    "grokCustomVoiceId": "",
    "grokCustomVoiceName": "",
    "choiceCount": 2,
    "adaptiveChoices": True,
    "tokenGoal": 5,
    "rewardChoice": "kalimba",
    "showTextLabels": True,
    "scheduledActivities": [
        "voice_companion",
        "pfs_matrix",
        "speech_mirror",
        "social_stories",
        "vocabulary",
        "matching",
        "memory",
        "emotions",
        "counting",
        "spatial",
        "routines",
        "aac",
        "calm_corner",
    ],
    "arabicDialect": "gulf",
    "currencyCode": "SAR",
    "motionScale": 50,
    "audioCeiling": 0.78,
    "soundSoftening": True,
    "timeDelayMs": 5000,
    "tapDebounceMs": 320,
    "exitHoldGuardMs": 1500,
    "personaStage": "child",
    "customSynonyms": {},
    "enabledOtsimoSkills": [
        "vehicle-choose",
        "fruit-choose",
        "choose-emotions",
        "memory-cards",
        "identical-matching",
        "counting-objects",
        "spatial-prepositions",
        "daily-routines",
    ],
}

VALID_ACTIVITY_IDS = frozenset(
    {
        "voice_companion",
        "social_stories",
        "pfs_matrix",
        "speech_mirror",
        "vocabulary",
        "matching",
        "memory",
        "aac",
        "emotions",
        "counting",
        "spatial",
        "routines",
        "calm_corner",
        "reward",
    }
)

MASTERY_DOMAINS: tuple[tuple[str, str, str], ...] = (
    ("pfs", "Mental Imagery (PFS)", "التخيل ودمج السمات"),
    ("speech", "Speech Garden", "حديقة الصوت"),
    ("vocabulary", "Words & Objects", "الكلمات والأشياء"),
    ("matching", "Matching", "المطابقة"),
    ("memory", "Memory Cards", "بطاقات الذاكرة"),
    ("aac", "I Want (AAC)", "أريد (التواصل)"),
    ("emotions", "Emotions", "المشاعر"),
    ("counting", "Counting", "العد"),
    ("money", "Everyday Money", "النقود اليومية"),
    ("spatial", "Spatial Concepts", "المكان والمواضع"),
    ("shapes", "Shapes & Forms", "الأشكال"),
    ("routines", "Daily Routines", "الروتين اليومي"),
)

VB_MAPP_DOMAIN_MAP: dict[str, tuple[str, str, str]] = {
    "pfs": ("VB-MAPP LRFFC (Feature, Function & Class)", "VB-MAPP الاستجابة بالسمة والوظيفة والفئة", "Lvl 2-3"),
    "speech": ("VB-MAPP Echoic & Vocal Mand", "VB-MAPP التقليد اللفظي والطلب الصوتي", "Lvl 1-2"),
    "vocabulary": ("VB-MAPP Listener Responding & Tact", "VB-MAPP استجابة المستمع والتسمية", "Lvl 1-2"),
    "matching": ("VB-MAPP Visual Perceptual & MTS", "VB-MAPP الإدراك البصري والمطابقة", "Lvl 1-3"),
    "memory": ("VB-MAPP Delayed MTS & Working Recall", "VB-MAPP المطابقة المؤجلة والذاكرة", "Lvl 2-3"),
    "aac": ("VB-MAPP Functional Mand (AAC)", "VB-MAPP الطلب الوظيفي بالتواصل البديل", "Lvl 1-3"),
    "emotions": ("VB-MAPP Social Behavior & Pragmatics", "VB-MAPP السلوك والتفاعل الاجتماعي", "Lvl 2-3"),
    "counting": ("VB-MAPP Math Readiness & 1:1", "VB-MAPP الاستعداد الحسابي والعد", "Lvl 3"),
    "money": ("VB-MAPP Functional Community Math", "VB-MAPP الحساب المجتمعي الوظيفي", "Lvl 3"),
    "spatial": ("VB-MAPP Prepositions & Spatial LRFFC", "VB-MAPP الظروف المكانية", "Lvl 2-3"),
    "shapes": ("VB-MAPP Geometric Forms VP-MTS", "VB-MAPP مطابقة الأشكال الهندسية", "Lvl 1-2"),
    "routines": ("VB-MAPP Independent Play & ADL", "VB-MAPP المهارات الحياتية والاستقلالية", "Lvl 1-3"),
}

SEED_COMMUNITY_ROUTINES: tuple[dict[str, Any], ...] = (
    {
        "id": "community-bathroom-independent",
        "author_name": "Dubai Autism Parent Network · BCBA Verified",
        "audience": "child",
        "vb_mapp_tag": "ADL Lvl 1-2",
        "title_en": "Independent Bathroom Routine (#1 & #2)",
        "title_ar": "روتين الحمام المستقل بالكامل",
        "description_en": "Clear 5-step bathroom hygiene sequence ready to swap with your own bathroom photos.",
        "description_ar": "خمس خطوات مصورة وواضحة لاستقلالية الحمام مع إمكانية وضع صور حمام منزلك.",
        "cover_image_url": "/assets/photos/place-bathroom.jpg",
        "stars": 214,
        "clones": 89,
        "verified": 1,
        "steps": [
            {"id": "bath-1", "order": 1, "titleEn": "Enter Bathroom & Close Door", "titleAr": "ادخل الحمام وأغلق الباب", "instructionEn": "Walk into your bathroom calmly and close the door gently.", "instructionAr": "ادخل الحمام بهدوء وأغلق الباب بلطف.", "imageUrl": "/assets/photos/place-bathroom.jpg"},
            {"id": "bath-2", "order": 2, "titleEn": "Sit Comfortably & Take Time", "titleAr": "اجلس بهدوء وخذ وقتك", "instructionEn": "Lower pants, sit comfortably, and take your calm time until finished.", "instructionAr": "اجلس براحة وهدوء حتى تنتهي تماماً.", "imageUrl": "/assets/photos/home-chair.jpg"},
            {"id": "bath-3", "order": 3, "titleEn": "Clean Carefully & Flush", "titleAr": "نظف جيداً واضغط السيفون", "instructionEn": "Use water/tissue cleanly, pull pants up, and press flush once.", "instructionAr": "تنظف بالماء جيداً، ارتدِ ملابسك، واضغط زر السيفون مرة واحدة.", "imageUrl": "/assets/photos/routine-sink-water.jpg"},
            {"id": "bath-4", "order": 4, "titleEn": "Wash Hands With Soap", "titleAr": "اغسل يديك بالصابون", "instructionEn": "Rub soap between both hands and rinse under clean water.", "instructionAr": "افرك يديك بالصابون جيداً ثم اشطفهما بالماء.", "imageUrl": "/assets/photos/routine-soap-hands.jpg"},
            {"id": "bath-5", "order": 5, "titleEn": "Dry Hands With Your Towel", "titleAr": "جفف يديك بمنشفتك", "instructionEn": "Dry both hands cleanly on your own towel. Great independence!", "instructionAr": "جفف يديك بمنشفتك الخاصة. عمل مستقل رائع!", "imageUrl": "/assets/photos/routine-towel.jpg"},
        ],
    },
    {
        "id": "community-cross-street",
        "author_name": "Safety First UAE · Caregiver Guild",
        "audience": "teen",
        "vb_mapp_tag": "Safety ADL Lvl 2-3",
        "title_en": "Crossing the Street Safely (Stop & Look)",
        "title_ar": "عبور الشارع بأمان (قف وانظر يميناً ويساراً)",
        "description_en": "Essential road-safety routine teaching full stop at the curb, checking left/right for cars, and walking calmly.",
        "description_ar": "خطوات الأمان الأساسية للوقوف عند الرصيف والتأكد من خلو الطريق من السيارات قبل العبور.",
        "cover_image_url": "/assets/photos/action-walk.jpg",
        "stars": 192,
        "clones": 74,
        "verified": 1,
        "steps": [
            {"id": "road-1", "order": 1, "titleEn": "Stop Completely at the Curb", "titleAr": "توقف تماماً على الرصيف", "instructionEn": "Stop both feet safely on the sidewalk before touching the road.", "instructionAr": "توقف بقدميك تماماً على الرصيف قبل النزول للشارع.", "imageUrl": "/assets/photos/gear-sneakers.jpg"},
            {"id": "road-2", "order": 2, "titleEn": "Look Left, Right, Then Left", "titleAr": "انظر يساراً ثم يميناً ثم يساراً", "instructionEn": "Turn your head left and right to check if any car or bus is moving.", "instructionAr": "التفت يساراً ويميناً للتأكد من عدم اقتراب أي سيارة أو حافلة.", "imageUrl": "/assets/photos/veh-car.jpg"},
            {"id": "road-3", "order": 3, "titleEn": "Wait Until Cars Fully Stop", "titleAr": "انتظر حتى تتوقف السيارات تماماً", "instructionEn": "If a car is coming, stay on the sidewalk until the road is clear.", "instructionAr": "إذا رأيت سيارة قادمة، ابقَ على الرصيف حتى تتوقف أو تمر.", "imageUrl": "/assets/photos/veh-bus.jpg"},
            {"id": "road-4", "order": 4, "titleEn": "Walk Straight Across Eyes Up", "titleAr": "اعبر بخط مستقيم ورأسك للأمام", "instructionEn": "Walk steadily straight across while keeping your eyes up and alert.", "instructionAr": "امشِ بخطوات ثابتة ومرفوع الرأس حتى تصل للرصيف المقابل.", "imageUrl": "/assets/photos/action-walk.jpg"},
        ],
    },
    {
        "id": "community-senior-dignity",
        "author_name": "Cairo & Dubai Memory Care Circle",
        "audience": "senior_dignity",
        "vb_mapp_tag": "Cognitive Dignity Support",
        "title_en": "Daily Home & Family Dignity Routine",
        "title_ar": "الروتين اليومي المرن لكبار السن ودعم الذاكرة",
        "description_en": "Respectful, high-clarity daily anchor for seniors & memory care using familiar family and home photos.",
        "description_ar": "دليل يومي واضح ومحترم لكبار السن ودعم الذاكرة باستخدام صور العائلة والمنزل الحقيقية.",
        "cover_image_url": "/assets/photos/place-home.jpg",
        "stars": 173,
        "clones": 61,
        "verified": 1,
        "steps": [
            {"id": "sen-1", "order": 1, "titleEn": "Good Morning at Home", "titleAr": "صباح الخير في منزلك الآمن", "instructionEn": "Sit comfortably and greet your family. Everything today is calm and unhurried.", "instructionAr": "اجلس براحة واطمئنان بين عائلتك. يومك هادئ ومنظم.", "imageUrl": "/assets/photos/person-mom.jpg"},
            {"id": "sen-2", "order": 2, "titleEn": "Morning Wash & Refresh", "titleAr": "الاغتسال الصباحي بهدوء", "instructionEn": "Visit the bathroom to wash your hands and face with warm water.", "instructionAr": "توجه إلى الحمام لغسل اليدين والوجه بماء دافئ ومنعش.", "imageUrl": "/assets/photos/place-bathroom.jpg"},
            {"id": "sen-3", "order": 3, "titleEn": "Warm Tea & Hydration", "titleAr": "شرب الشاي والماء", "instructionEn": "Enjoy your warm cup of tea and a glass of water at the table.", "instructionAr": "استمتع بكوب الشاي الدافئ وكوب من الماء على الطاولة.", "imageUrl": "/assets/photos/aac-tea.jpg"},
            {"id": "sen-4", "order": 4, "titleEn": "Relaxed Family Time", "titleAr": "وقت الجلوس العائلي المريح", "instructionEn": "Rest in your favorite chair and talk or browse family photos.", "instructionAr": "استرح على مقعدك المفضل وتحدث بهدوء مع العائلة.", "imageUrl": "/assets/photos/person-dad.jpg"},
        ],
    },
    {
        "id": "community-football-juggling",
        "author_name": "Coach Kareem · Youth Skills Lab",
        "audience": "teen",
        "vb_mapp_tag": "Motor Coordination Lvl 3",
        "title_en": "Football Ball-Control & Juggling Steps",
        "title_ar": "خطوات التحكم وتنطيط كرة القدم بتركيز",
        "description_en": "Structured 4-step progression from single drop-kick catch to alternating left-right juggling.",
        "description_ar": "تدرج عملي من أربع خطوات لتعلم التحكم وتنطيط كرة القدم بدون تشتت.",
        "cover_image_url": "/assets/photos/gear-soccer-ball.jpg",
        "stars": 164,
        "clones": 58,
        "verified": 1,
        "steps": [
            {"id": "soc-1", "order": 1, "titleEn": "Lace Sneakers Tightly", "titleAr": "اربط الحذاء الرياضي بإحكام", "instructionEn": "Put on your sneakers and stand in an open space with the ball in both hands.", "instructionAr": "ارتدِ حذاءك الرياضي وقف في مساحة مفتوحة ممسكاً الكرة بيديك.", "imageUrl": "/assets/photos/gear-sneakers.jpg"},
            {"id": "soc-2", "order": 2, "titleEn": "Drop, One Touch, Catch", "titleAr": "إسقاط ولمسة واحدة ثم إمساك", "instructionEn": "Drop the ball, tap it softly upward with your laces, and catch it with your hands 5 times.", "instructionAr": "أسقط الكرة، المسها لأعلى ببطن/وجه القدم بهدوء، ثم أمسكها بيديك خمس مرات.", "imageUrl": "/assets/photos/gear-soccer-ball.jpg"},
            {"id": "soc-3", "order": 3, "titleEn": "Two Touches Right & Left", "titleAr": "لمستان متتاليتان يمين ويسار", "instructionEn": "Tap once with right foot, once with left foot, keeping knees slightly bent.", "instructionAr": "المس الكرة مرة بالقدم اليمنى ومرة باليسرى مع ثني الركبتين قليلاً.", "imageUrl": "/assets/photos/action-walk.jpg"},
            {"id": "soc-4", "order": 4, "titleEn": "Steady Rhythm & Hydrate", "titleAr": "حافظ على الإيقاع واشرب الماء", "instructionEn": "Count your personal record calmly, then take a refreshing sip of water.", "instructionAr": "عدّ أفضل رقم وصلت إليه بهدوء ثم اشرب الماء للانتعاش.", "imageUrl": "/assets/photos/food-water-bottle.jpg"},
        ],
    },
    {
        "id": "community-ride-bicycle",
        "author_name": "Mazin's Dad · Dubai",
        "audience": "child",
        "vb_mapp_tag": "Gross Motor & Focus Lvl 2",
        "title_en": "Riding My Bicycle Safely (Eyes Ahead!)",
        "title_ar": "ركوب الدراجة بثبات والنظر للأمام",
        "description_en": "Step-by-step bicycle confidence focusing on keeping eyes forward (not looking down at pedals) and steady speed.",
        "description_ar": "خطوات ركوب الدراجة بثقة مع التركيز على النظر للأمام بدلاً من النظر للأرض والحفاظ على توازن السرعة.",
        "cover_image_url": "/assets/photos/veh-bicycle.jpg",
        "stars": 148,
        "clones": 67,
        "verified": 1,
        "steps": [
            {"id": "bike-1", "order": 1, "titleEn": "Put On Sneakers & Check Bike", "titleAr": "ارتدِ حذاءك وجهّز الدراجة", "instructionEn": "Wear your comfortable sneakers and hold both handlebars firmly.", "instructionAr": "ارتدِ حذاءك المريح وأمسك مقود الدراجة بكلتا يديك بثبات.", "imageUrl": "/assets/photos/gear-sneakers.jpg"},
            {"id": "bike-2", "order": 2, "titleEn": "Sit Tall & Feet on Pedals", "titleAr": "اجلس باستقامة وضع قدميك على البدال", "instructionEn": "Sit comfortably on the seat and rest your feet securely on the pedals.", "instructionAr": "اجلس بثبات على المقعد وضع قدميك على البدال استعداداً للانطلاق.", "imageUrl": "/assets/photos/veh-bicycle.jpg"},
            {"id": "bike-3", "order": 3, "titleEn": "Look Forward at the Path!", "titleAr": "انظر للأمام دائماً ولا تنظر للأرض!", "instructionEn": "Keep your eyes looking straight ahead at the park path while pedaling steadily.", "instructionAr": "اجعل عينيك تنظران للأمام نحو الطريق وادفع البدال بسرعة متوازنة ومستمرة.", "imageUrl": "/assets/photos/place-park.jpg"},
            {"id": "bike-4", "order": 4, "titleEn": "Gentle Brake & Proud Smile", "titleAr": "توقف بهدوء وابتسم بفخر", "instructionEn": "Squeeze brakes gently to stop and put both feet safely on the ground.", "instructionAr": "اضغط الفرامل بلطف للتوقف وضع قدميك بأمان على الأرض. بطل رائع!", "imageUrl": "/assets/photos/veh-bicycle-alt.jpg"},
        ],
    },
    {
        "id": "community-cafe-order",
        "author_name": "Abu Dhabi Teen Life Skills Hub",
        "audience": "teen",
        "vb_mapp_tag": "Community Math & Mand Lvl 3",
        "title_en": "Ordering & Checking Change at a Cafe",
        "title_ar": "الطلب من المقهى وحساب الباقي بثقة",
        "description_en": "Real-world teen autonomy: choosing from the menu, speaking clearly, paying cash/card, and checking change.",
        "description_ar": "مهارة استقلالية عملية لاختيار الطلب والتحدث بوضوح والدفع واستلام الباقي.",
        "cover_image_url": "/assets/photos/money-20.jpg",
        "stars": 136,
        "clones": 49,
        "verified": 1,
        "steps": [
            {"id": "cafe-1", "order": 1, "titleEn": "Pick Drink & Snack Calmly", "titleAr": "اختر مشروبك ووجبتك بهدوء", "instructionEn": "Look at the menu and choose one drink or sandwich before reaching the counter.", "instructionAr": "انظر للقائمة واختر مشروباً أو شطيرة قبل الوصول للكاشير.", "imageUrl": "/assets/photos/food-sandwich.jpg"},
            {"id": "cafe-2", "order": 2, "titleEn": "Say Order + 'Please'", "titleAr": "اطلب بوضوح وقل من فضلك", "instructionEn": "Look toward the cashier and say: 'One juice please' (or tap your AAC card).", "instructionAr": "تحدث بهدوء مع البائع وقل: «عصير واحد من فضلك».", "imageUrl": "/assets/photos/food-orange-juice.jpg"},
            {"id": "cafe-3", "order": 3, "titleEn": "Hand Bill & Count Change", "titleAr": "سلّم النقود وتأكد من الباقي", "instructionEn": "Hand over your bill, wait for your receipt and change, and put change in your pocket.", "instructionAr": "سلّم النقود، انتظر الفاتورة والباقي بهدوء، وضع الباقي في محفظتك.", "imageUrl": "/assets/photos/money-20.jpg"},
            {"id": "cafe-4", "order": 4, "titleEn": "Say 'Thank You' & Enjoy", "titleAr": "قل شكراً واجلس للاستمتاع", "instructionEn": "Say 'Thank you!' clearly, take your tray, and sit comfortably at your table.", "instructionAr": "قل «شكراً» بوضوح وخذ طلبك واجلس بهدوء على طاولتك.", "imageUrl": "/assets/photos/home-table.jpg"},
        ],
    },
    {
        "id": "community-theme-park-queue",
        "author_name": "UAE Sensory-Friendly Outings",
        "audience": "child",
        "vb_mapp_tag": "Social Waiting Lvl 2",
        "title_en": "Waiting My Turn Calmly in a Queue",
        "title_ar": "انتظار دوري بهدوء في الطابور والملاهي",
        "description_en": "Prepares kids for theme-park lines and busy outings with calm breathing and headphones.",
        "description_ar": "يهيّئ الطفل للوقوف في طابور الألعاب والأماكن المزدحمة بهدوء واطمئنان.",
        "cover_image_url": "/assets/photos/gear-headphones.jpg",
        "stars": 127,
        "clones": 44,
        "verified": 1,
        "steps": [
            {"id": "que-1", "order": 1, "titleEn": "Stand Behind the Person Ahead", "titleAr": "قف خلف الشخص الذي أمامك", "instructionEn": "Leave one comfortable step of space behind the person in front of you.", "instructionAr": "قف بهدوء واترك مسافة مريحة خلف الشخص الذي أمامك في الدور.", "imageUrl": "/assets/photos/person-friend.jpg"},
            {"id": "que-2", "order": 2, "titleEn": "Use Headphones if Loud", "titleAr": "ضع السماعات إذا كان المكان صاخباً", "instructionEn": "Put on your headphones or take slow breaths while the line moves.", "instructionAr": "ارتدِ سماعاتك الهادئة أو تنفس ببطء ريثما يتحرك الطابور.", "imageUrl": "/assets/photos/gear-headphones.jpg"},
            {"id": "que-3", "order": 3, "titleEn": "Step Forward When Invited", "titleAr": "تقدم عندما يحين دورك", "instructionEn": "When the attendant waves you in, walk forward calmly.", "instructionAr": "عندما يشير لك الموظف بأن دورك قد حان، تقدم بابتسامة هادئة.", "imageUrl": "/assets/photos/emo-calm.jpg"},
            {"id": "que-4", "order": 4, "titleEn": "Enjoy Your Turn!", "titleAr": "استمتع بوقتك الرائع!", "instructionEn": "You waited patiently for your turn. Have a wonderful time!", "instructionAr": "لقد انتظرت دورك بصبر رائع. استمتع بوقتك الآن!", "imageUrl": "/assets/photos/emo-happy.jpg"},
        ],
    },
    {
        "id": "community-clear-dishes",
        "author_name": "Alexandria & Sharjah Home Habits",
        "audience": "teen",
        "vb_mapp_tag": "Home Responsibility ADL Lvl 2-3",
        "title_en": "Clearing My Plate & Washing Dishes",
        "title_ar": "رفع طبقي وغسله بعد الأكل",
        "description_en": "Builds everyday family teamwork after meals for kids and teens.",
        "description_ar": "نظام يومي عملي للأبناء والمراهقين لرفع الأطباق وغسلها بعد الوجبات.",
        "cover_image_url": "/assets/photos/place-kitchen.jpg",
        "stars": 119,
        "clones": 41,
        "verified": 1,
        "steps": [
            {"id": "dish-1", "order": 1, "titleEn": "Carry Plate & Cup to Kitchen", "titleAr": "احمل الطبق والكوب إلى المطبخ", "instructionEn": "Hold your plate and cup with both hands and walk calmly to the kitchen sink.", "instructionAr": "احمل طبقك وكوبك بكلتا يديك وتوجه بهدوء إلى حوض المطبخ.", "imageUrl": "/assets/photos/home-table.jpg"},
            {"id": "dish-2", "order": 2, "titleEn": "Rinse & Scrub With Soap", "titleAr": "اشطف واغسل بالإسفنجة والصابون", "instructionEn": "Rinse food crumbs off and wash plate and cup cleanly with soapy sponge.", "instructionAr": "اشطف بقايا الطعام ثم اغسل الطبق والكوب بالصابون جيداً.", "imageUrl": "/assets/photos/routine-sink-water.jpg"},
            {"id": "dish-3", "order": 3, "titleEn": "Place Neatly on Drying Rack", "titleAr": "ضع الأطباق في مصفاة التجفيف", "instructionEn": "Rinse soap away completely and set dishes safely on the rack.", "instructionAr": "اشطف الصابون بالماء وضع الطبق والكوب بترتيب ليجفّا.", "imageUrl": "/assets/photos/home-cup.jpg"},
            {"id": "dish-4", "order": 4, "titleEn": "Dry Hands & Wipe Counter", "titleAr": "جفف يديك ونظف الرخامة", "instructionEn": "Dry your hands with the towel. Kitchen looks spotless!", "instructionAr": "جفف يديك بالمنشفة. المطبخ نظيف ومرتب بفضلك!", "imageUrl": "/assets/photos/routine-towel.jpg"},
        ],
    },
)

VALID_DOMAINS = frozenset(d[0] for d in MASTERY_DOMAINS)

PROMPT_LEVEL_META: tuple[tuple[int, str, str], ...] = (
    (0, "Independent", "مستقل"),
    (1, "Visual Dim", "تلميح بصري خفيف"),
    (2, "Guided Cue", "توجيه مرئي"),
    (3, "Full Guided", "توجيه كامل"),
)


def get_db_path() -> Path:
    """Resolve active SQLite database path (supports NOOR_DB_PATH override & Vercel /tmp)."""
    override = os.environ.get("NOOR_DB_PATH")
    if override:
        return Path(override)
    if os.environ.get("VERCEL") or not os.access(str(BASE_DIR), os.W_OK):
        return Path("/tmp/maze.db")
    return DEFAULT_DB_PATH


def get_uploads_dir() -> Path:
    """Resolve uploads directory (supports NOOR_UPLOADS_DIR override & Vercel /tmp)."""
    override = os.environ.get("NOOR_UPLOADS_DIR")
    if override:
        path = Path(override)
    elif os.environ.get("VERCEL") or not os.access(str(BASE_DIR), os.W_OK):
        path = Path("/tmp/maze_uploads")
    else:
        path = UPLOADS_DIR
    path.mkdir(parents=True, exist_ok=True)
    return path


def utc_now_iso() -> str:
    """Return current UTC timestamp in clean ISO-8601 format."""
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def hash_pin(pin: str) -> str:
    """Hash a learner/parent PIN with PBKDF2-HMAC-SHA256 and a random 16-byte salt."""
    salt = secrets.token_bytes(16)
    dk = hashlib.pbkdf2_hmac("sha256", pin.encode("utf-8"), salt, PIN_HASH_ITERATIONS)
    return f"pbkdf2_sha256${PIN_HASH_ITERATIONS}${salt.hex()}${dk.hex()}"


def verify_pin_hash(pin: str, stored_hash: str | None) -> bool:
    """Verify a candidate PIN against a stored PBKDF2-HMAC hash in constant time."""
    if not stored_hash or not pin:
        return False
    parts = stored_hash.split("$")
    if len(parts) != 4 or parts[0] != "pbkdf2_sha256":
        return False
    try:
        iterations = int(parts[1])
        salt = bytes.fromhex(parts[2])
        expected_hex = parts[3]
    except ValueError:
        return False
    dk = hashlib.pbkdf2_hmac("sha256", pin.encode("utf-8"), salt, iterations)
    return hmac.compare_digest(dk.hex(), expected_hex)


def deep_merge_dict(base: dict[str, Any], patch: dict[str, Any]) -> dict[str, Any]:
    """Safely deep-merge two dicts (lists and scalars in patch replace base)."""
    merged = copy.deepcopy(base)
    for key, value in patch.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge_dict(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def normalize_sensory_profile(
    current: dict[str, Any] | None = None,
    patch: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Ensure sensory_profile always contains all required schema.ts fields."""
    merged = copy.deepcopy(DEFAULT_SENSORY_PROFILE)
    if current:
        merged = deep_merge_dict(merged, current)
    if patch:
        merged = deep_merge_dict(merged, patch)

    if merged.get("language") not in ("en", "ar"):
        merged["language"] = "en"
    if merged.get("theme") not in ("calm", "otsimo", "dusk"):
        merged["theme"] = "calm"
    if merged.get("motion") not in ("gentle", "off"):
        merged["motion"] = "gentle"
    if merged.get("choiceCount") not in (2, 3, 4):
        merged["choiceCount"] = 2
    if merged.get("rewardChoice") not in ("kalimba", "bubbles", "video"):
        merged["rewardChoice"] = "kalimba"
    if merged.get("voiceProvider") not in ("gemini", "grok", "elevenlabs", "openai", "neural_free"):
        merged["voiceProvider"] = "gemini"
    if not isinstance(merged.get("voiceEn"), str) or not merged["voiceEn"].strip():
        merged["voiceEn"] = "Aoede"
    if not isinstance(merged.get("voiceAr"), str) or not merged["voiceAr"].strip():
        merged["voiceAr"] = "Aoede"

    merged["soundMaster"] = bool(merged.get("soundMaster", False))
    merged["speechEnabled"] = bool(merged.get("speechEnabled", True))
    merged["effectsEnabled"] = bool(merged.get("effectsEnabled", True))
    merged["praiseEnabled"] = bool(merged.get("praiseEnabled", True))
    merged["adaptiveChoices"] = bool(merged.get("adaptiveChoices", True))
    merged["showTextLabels"] = bool(merged.get("showTextLabels", True))

    try:
        rate = float(merged.get("speechRate", 0.9))
        merged["speechRate"] = round(min(1.5, max(0.5, rate)), 2)
    except (TypeError, ValueError):
        merged["speechRate"] = 0.9

    try:
        goal = int(merged.get("tokenGoal", 5))
        merged["tokenGoal"] = min(15, max(1, goal))
    except (TypeError, ValueError):
        merged["tokenGoal"] = 5

    scheduled = merged.get("scheduledActivities")
    if isinstance(scheduled, list):
        merged["scheduledActivities"] = [a for a in scheduled if a in VALID_ACTIVITY_IDS]
    else:
        merged["scheduledActivities"] = list(DEFAULT_SENSORY_PROFILE["scheduledActivities"])

    skills = merged.get("enabledOtsimoSkills")
    if isinstance(skills, list):
        merged["enabledOtsimoSkills"] = [str(s) for s in skills]
    else:
        merged["enabledOtsimoSkills"] = list(DEFAULT_SENSORY_PROFILE["enabledOtsimoSkills"])

    if merged.get("personaStage") not in ("child", "teen", "senior_dignity"):
        merged["personaStage"] = "child"

    raw_syns = merged.get("customSynonyms")
    if isinstance(raw_syns, dict):
        clean_syns: dict[str, list[str]] = {}
        for k, vals in raw_syns.items():
            ck = str(k).strip().lower()
            if not ck:
                continue
            if isinstance(vals, list):
                cvals = [str(v).strip() for v in vals if str(v).strip()]
                if cvals:
                    clean_syns[ck] = cvals[:20]
        merged["customSynonyms"] = clean_syns
    else:
        merged["customSynonyms"] = {}

    # Omit optional rewardVideoUrl when None or empty string
    reward_video_url = merged.get("rewardVideoUrl")
    if reward_video_url is None or reward_video_url == "":
        merged.pop("rewardVideoUrl", None)
    else:
        merged["rewardVideoUrl"] = str(reward_video_url)

    return merged


def get_connection(db_path: Path | None = None) -> sqlite3.Connection:
    """Open a SQLite connection configured with WAL mode, foreign keys, and Row factory."""
    path = db_path or get_db_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), check_same_thread=False, timeout=15.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA foreign_keys=ON;")
    conn.execute("PRAGMA synchronous=NORMAL;")
    return conn


@contextmanager
def db_session(db_path: Path | None = None) -> Iterator[sqlite3.Connection]:
    """Transactional context manager for SQLite operations."""
    conn = get_connection(db_path)
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(db_path: Path | None = None) -> None:
    """Create all required tables and indexes if they do not exist."""
    with db_session(db_path) as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS profiles (
                id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                age INTEGER NOT NULL,
                developmental_note TEXT NOT NULL DEFAULT '',
                avatar_url TEXT,
                pin_hash TEXT,
                sensory_profile_json TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS sessions (
                id TEXT PRIMARY KEY,
                profile_id TEXT NOT NULL REFERENCES profiles(id) ON DELETE CASCADE,
                activity TEXT NOT NULL,
                started_at TEXT NOT NULL,
                ended_at TEXT,
                trials_count INTEGER NOT NULL DEFAULT 0,
                independent_count INTEGER NOT NULL DEFAULT 0,
                stars_earned INTEGER NOT NULL DEFAULT 0,
                completed INTEGER NOT NULL DEFAULT 0
            );

            CREATE INDEX IF NOT EXISTS idx_sessions_profile_started
                ON sessions(profile_id, started_at DESC);

            CREATE TABLE IF NOT EXISTS trials (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                client_trial_id TEXT NOT NULL UNIQUE,
                profile_id TEXT NOT NULL REFERENCES profiles(id) ON DELETE CASCADE,
                session_id TEXT NOT NULL,
                activity TEXT NOT NULL,
                domain TEXT NOT NULL,
                target_id TEXT NOT NULL,
                target_label TEXT NOT NULL,
                distractor_ids_json TEXT NOT NULL DEFAULT '[]',
                choice_count INTEGER NOT NULL DEFAULT 2,
                first_try_correct INTEGER NOT NULL DEFAULT 0,
                completed INTEGER NOT NULL DEFAULT 1,
                prompt_level INTEGER NOT NULL DEFAULT 0,
                wrong_attempts INTEGER NOT NULL DEFAULT 0,
                latency_ms INTEGER NOT NULL DEFAULT 0,
                language TEXT NOT NULL DEFAULT 'en',
                created_at TEXT NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_trials_profile_created
                ON trials(profile_id, created_at DESC);

            CREATE INDEX IF NOT EXISTS idx_trials_profile_domain
                ON trials(profile_id, domain);

            CREATE TABLE IF NOT EXISTS media_assets (
                id TEXT PRIMARY KEY,
                profile_id TEXT NOT NULL REFERENCES profiles(id) ON DELETE CASCADE,
                kind TEXT NOT NULL,
                category TEXT NOT NULL,
                label_en TEXT NOT NULL,
                label_ar TEXT NOT NULL,
                spoken_en TEXT NOT NULL DEFAULT '',
                spoken_ar TEXT NOT NULL DEFAULT '',
                file_url TEXT NOT NULL,
                mime_type TEXT NOT NULL,
                size_bytes INTEGER NOT NULL DEFAULT 0,
                file_blob BLOB,
                created_at TEXT NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_media_profile_created
                ON media_assets(profile_id, created_at DESC);

            CREATE TABLE IF NOT EXISTS share_tokens (
                token TEXT PRIMARY KEY,
                profile_id TEXT NOT NULL REFERENCES profiles(id) ON DELETE CASCADE,
                note TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL,
                expires_at TEXT NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_share_profile
                ON share_tokens(profile_id);

            CREATE TABLE IF NOT EXISTS api_settings (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS custom_routines (
                id TEXT PRIMARY KEY,
                profile_id TEXT NOT NULL REFERENCES profiles(id) ON DELETE CASCADE,
                title_en TEXT NOT NULL,
                title_ar TEXT NOT NULL,
                description_en TEXT NOT NULL,
                description_ar TEXT NOT NULL,
                cover_image_url TEXT NOT NULL,
                steps_json TEXT NOT NULL,
                source TEXT NOT NULL DEFAULT 'ai',
                cloned_from_id TEXT,
                created_at TEXT NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_custom_routines_profile
                ON custom_routines(profile_id, created_at DESC);

            CREATE TABLE IF NOT EXISTS routine_step_overrides (
                profile_id TEXT NOT NULL REFERENCES profiles(id) ON DELETE CASCADE,
                pack_id TEXT NOT NULL,
                step_id TEXT NOT NULL,
                image_url TEXT NOT NULL DEFAULT '',
                video_url TEXT NOT NULL DEFAULT '',
                note TEXT NOT NULL DEFAULT '',
                updated_at TEXT NOT NULL,
                PRIMARY KEY (profile_id, pack_id, step_id)
            );

            CREATE TABLE IF NOT EXISTS community_routines (
                id TEXT PRIMARY KEY,
                author_name TEXT NOT NULL,
                audience TEXT NOT NULL DEFAULT 'child',
                vb_mapp_tag TEXT NOT NULL DEFAULT 'ADL Lvl 1-2',
                title_en TEXT NOT NULL,
                title_ar TEXT NOT NULL,
                description_en TEXT NOT NULL,
                description_ar TEXT NOT NULL,
                cover_image_url TEXT NOT NULL,
                video_url TEXT NOT NULL DEFAULT '',
                steps_json TEXT NOT NULL,
                stars INTEGER NOT NULL DEFAULT 1,
                clones INTEGER NOT NULL DEFAULT 0,
                verified INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS community_stars (
                template_id TEXT NOT NULL REFERENCES community_routines(id) ON DELETE CASCADE,
                profile_id TEXT NOT NULL,
                created_at TEXT NOT NULL,
                PRIMARY KEY (template_id, profile_id)
            );
            """
        )
        # Safe migration for existing databases
        cr_cols = {row["name"] for row in conn.execute("PRAGMA table_info(custom_routines)").fetchall()}
        if "cloned_from_id" not in cr_cols:
            conn.execute("ALTER TABLE custom_routines ADD COLUMN cloned_from_id TEXT")
        # Idempotently seed the 8 curated Community Routines
        now_seed = utc_now_iso()
        for tpl in SEED_COMMUNITY_ROUTINES:
            conn.execute(
                """
                INSERT OR IGNORE INTO community_routines (
                    id, author_name, audience, vb_mapp_tag, title_en, title_ar,
                    description_en, description_ar, cover_image_url, video_url,
                    steps_json, stars, clones, verified, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    tpl["id"],
                    tpl["author_name"],
                    tpl["audience"],
                    tpl["vb_mapp_tag"],
                    tpl["title_en"],
                    tpl["title_ar"],
                    tpl["description_en"],
                    tpl["description_ar"],
                    tpl["cover_image_url"],
                    tpl.get("video_url", ""),
                    json.dumps(tpl["steps"], ensure_ascii=False),
                    int(tpl["stars"]),
                    int(tpl["clones"]),
                    int(tpl.get("verified", 1)),
                    now_seed,
                ),
            )
        # Safe migration for existing databases created before file_blob existed
        cols = {row["name"] for row in conn.execute("PRAGMA table_info(media_assets)").fetchall()}
        if "file_blob" not in cols:
            conn.execute("ALTER TABLE media_assets ADD COLUMN file_blob BLOB")
        # Upgrade existing profiles to ElevenLabs SOTA locked voice (Salma AR / Sarah EN)
        rows = conn.execute("SELECT id, sensory_profile_json FROM profiles").fetchall()
        for r in rows:
            try:
                sp = json.loads(r["sensory_profile_json"])
            except Exception:
                continue
            if sp.get("voiceProvider") in (None, "neural_free", "gemini") or sp.get("voiceEn") in (None, "Erinome") or str(sp.get("voiceEn", "")).endswith("Neural"):
                sp["voiceProvider"] = "elevenlabs"
                sp["voiceEn"] = "Aoede"
                sp["voiceAr"] = "Aoede"
                conn.execute(
                    "UPDATE profiles SET sensory_profile_json = ? WHERE id = ?",
                    (json.dumps(sp), r["id"]),
                )
        # Upgrade legacy placeholder learner name to Mazin while preserving all ABA trial records
        conn.execute(
            "UPDATE profiles SET name = 'Mazin' WHERE id = 'profile-yousef' AND name = 'Yousef'"
        )


def row_to_profile(row: sqlite3.Row) -> dict[str, Any]:
    """Serialize a profiles SQLite row to the locked Profile interface."""
    try:
        raw_sensory = json.loads(row["sensory_profile_json"])
    except (TypeError, json.JSONDecodeError):
        raw_sensory = {}

    profile: dict[str, Any] = {
        "id": row["id"],
        "name": row["name"],
        "age": int(row["age"]),
        "developmental_note": row["developmental_note"] or "",
        "pin_set": bool(row["pin_hash"]),
        "sensory_profile": normalize_sensory_profile(raw_sensory),
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
    }
    if row["avatar_url"]:
        profile["avatar_url"] = row["avatar_url"]
    return profile


def row_to_session(row: sqlite3.Row) -> dict[str, Any]:
    """Serialize a sessions SQLite row to the locked SessionRecord interface."""
    session: dict[str, Any] = {
        "id": row["id"],
        "profile_id": row["profile_id"],
        "activity": row["activity"],
        "started_at": row["started_at"],
        "trials_count": int(row["trials_count"]),
        "independent_count": int(row["independent_count"]),
        "stars_earned": int(row["stars_earned"]),
        "completed": bool(row["completed"]),
    }
    if row["ended_at"]:
        session["ended_at"] = row["ended_at"]
    return session


def row_to_trial(row: sqlite3.Row) -> dict[str, Any]:
    """Serialize a trials SQLite row to the locked TrialRecord interface."""
    try:
        distractors = json.loads(row["distractor_ids_json"])
        if not isinstance(distractors, list):
            distractors = []
    except (TypeError, json.JSONDecodeError):
        distractors = []

    return {
        "client_trial_id": row["client_trial_id"],
        "profile_id": row["profile_id"],
        "session_id": row["session_id"],
        "activity": row["activity"],
        "domain": row["domain"],
        "target_id": row["target_id"],
        "target_label": row["target_label"],
        "distractor_ids": [str(x) for x in distractors],
        "choice_count": int(row["choice_count"]),
        "first_try_correct": bool(row["first_try_correct"]),
        "completed": bool(row["completed"]),
        "prompt_level": int(row["prompt_level"]),
        "wrong_attempts": int(row["wrong_attempts"]),
        "latency_ms": int(row["latency_ms"]),
        "language": row["language"] if row["language"] in ("en", "ar") else "en",
        "created_at": row["created_at"],
        "synced": True,
    }


def row_to_media(row: sqlite3.Row) -> dict[str, Any]:
    """Serialize a media_assets SQLite row to the locked MediaAsset interface."""
    asset: dict[str, Any] = {
        "id": row["id"],
        "profile_id": row["profile_id"],
        "kind": row["kind"],
        "category": row["category"],
        "label_en": row["label_en"],
        "label_ar": row["label_ar"],
        "file_url": row["file_url"],
        "mime_type": row["mime_type"],
        "size_bytes": int(row["size_bytes"]),
        "created_at": row["created_at"],
    }
    if row["spoken_en"]:
        asset["spoken_en"] = row["spoken_en"]
    if row["spoken_ar"]:
        asset["spoken_ar"] = row["spoken_ar"]
    return asset


def get_profile_row(conn: sqlite3.Connection, profile_id: str) -> sqlite3.Row | None:
    """Fetch a raw profile row by ID."""
    return conn.execute("SELECT * FROM profiles WHERE id = ?", (profile_id,)).fetchone()


def get_api_settings_map(conn: sqlite3.Connection) -> dict[str, str]:
    """Return all saved provider settings as a key -> value dictionary."""
    rows = conn.execute("SELECT key, value FROM api_settings").fetchall()
    return {str(r["key"]): str(r["value"]) for r in rows}


def upsert_api_settings(conn: sqlite3.Connection, updates: dict[str, str]) -> None:
    """Persist non-None provider settings into api_settings."""
    now = utc_now_iso()
    for k, v in updates.items():
        clean = v.strip()
        if clean:
            conn.execute(
                """
                INSERT INTO api_settings (key, value, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET value = excluded.value, updated_at = excluded.updated_at
                """,
                (k, clean, now),
            )
        else:
            conn.execute("DELETE FROM api_settings WHERE key = ?", (k,))


def row_to_routine(row: sqlite3.Row) -> dict[str, Any]:
    """Serialize a custom_routines SQLite row to RoutinePack."""
    try:
        steps = json.loads(row["steps_json"])
        if not isinstance(steps, list):
            steps = []
    except (TypeError, json.JSONDecodeError):
        steps = []
    out: dict[str, Any] = {
        "id": row["id"],
        "titleEn": row["title_en"],
        "titleAr": row["title_ar"],
        "descriptionEn": row["description_en"],
        "descriptionAr": row["description_ar"],
        "coverImageUrl": row["cover_image_url"],
        "steps": steps,
        "isCustom": True,
        "source": row["source"],
        "createdAt": row["created_at"],
    }
    if "cloned_from_id" in row.keys() and row["cloned_from_id"]:
        out["clonedFromId"] = row["cloned_from_id"]
    return out
