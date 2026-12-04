"""
Fetch, resize, and verify real, age-respectful high-resolution photographs for Noor Studio
into frontend/public/assets/photos/<id>.jpg.

Sources:
- Wikimedia Commons API (public domain / CC photography, including real US banknotes)
- Openverse API (CC-licensed real photography from Rawpixel, StockSnap, Flickr, Wikimedia)

Usage:
    python tools/fetch_photos.py
    python tools/fetch_photos.py --only emo-happy emo-sad
    python tools/fetch_photos.py --force
"""
from __future__ import annotations

import argparse
import io
import json
import sys
import time
from pathlib import Path
from typing import Any

import httpx
from PIL import Image, ImageOps

PROJECT_ROOT = Path(r"C:\Users\user\.gemini\noor-autism-platform")
OUT_PHOTO_DIR = PROJECT_ROOT / "frontend" / "public" / "assets" / "photos"
TRACKER_PATH = Path(r"C:\Users\user\.gemini\antigravity-cli\brain\61449c39-8541-442c-b178-6ba0cbdcaab3\scratch\photo_sources.json")

USER_AGENT = "NoorStudioEducationalApp/1.0 (https://noor.local; educational-autism-tool)"
HEADERS = {"User-Agent": USER_AGENT}

TARGET_SIZE = (640, 480)
PAD_BG = (248, 245, 240)

BAD_TITLE_TOKENS = (
    "cartoon",
    "clipart",
    "vector",
    "illustration",
    "drawing",
    "sketch",
    "painting",
    "watercolor",
    "statue",
    "sculpture",
    "diagram",
    "logo",
    "icon",
    "sticker",
    "graffiti",
    "poster",
    "meme",
    "plush",
    "toy ",
    "doll",
    "figurine",
    "lego",
    "silhouette",
    "outline",
    "coloring",
    "stamp",
    "engraving",
    "lithograph",
    "woodcut",
    "vintage 18",
    "19th century",
    "cemetery",
    "funeral",
    "weapon",
    "gun",
    "blood",
    "beer",
    "wine",
    "alcohol",
    "cigarette",
    "smoking",
)

# Each spec: (id, source_type, query_or_file, fallback_wikimedia_query, mode, skip_index)
# mode: "fit" | "portrait" | "pad"
PHOTO_SPECS: list[dict[str, Any]] = [
    # --- VEHICLES (8 + 3 alts = 11) ---
    {"id": "veh-car", "src": "openverse", "q": "modern sedan car road", "fb": "modern passenger car parked", "mode": "fit", "pick": 0},
    {"id": "veh-car-alt", "src": "openverse", "q": "red hatchback car street", "fb": "red automobile road", "mode": "fit", "pick": 0},
    {"id": "veh-train", "src": "openverse", "q": "passenger train railway tracks", "fb": "modern passenger train station", "mode": "fit", "pick": 0},
    {"id": "veh-train-alt", "src": "openverse", "q": "high speed train station", "fb": "commuter train tracks", "mode": "fit", "pick": 0},
    {"id": "veh-bus", "src": "openverse", "q": "city transit bus street", "fb": "city bus street", "mode": "fit", "pick": 0},
    {"id": "veh-airplane", "src": "openverse", "q": "commercial passenger airplane sky", "fb": "commercial jet airplane flying", "mode": "fit", "pick": 0},
    {"id": "veh-bicycle", "src": "openverse", "q": "mountain bicycle parked outdoors", "fb": "bicycle parked park", "mode": "fit", "pick": 0},
    {"id": "veh-bicycle-alt", "src": "openverse", "q": "road bicycle handlebar wheels", "fb": "city bicycle outdoor", "mode": "fit", "pick": 0},
    {"id": "veh-boat", "src": "openverse", "q": "white sailboat calm blue water", "fb": "boat floating calm water", "mode": "fit", "pick": 0},
    {"id": "veh-motorcycle", "src": "openverse", "q": "modern motorcycle parked road", "fb": "motorcycle parked street", "mode": "fit", "pick": 0},
    {"id": "veh-truck", "src": "openverse", "q": "cargo delivery truck highway", "fb": "semi truck highway", "mode": "fit", "pick": 0},

    # --- FOOD (10 + 3 alts = 13) ---
    {"id": "food-apple", "src": "openverse", "q": "fresh red apple closeup", "fb": "red apple fruit closeup", "mode": "fit", "pick": 0},
    {"id": "food-apple-alt", "src": "openverse", "q": "green apple fruit wooden table", "fb": "green granny smith apple", "mode": "fit", "pick": 0},
    {"id": "food-banana", "src": "openverse", "q": "fresh yellow bananas bunch", "fb": "yellow bananas fruit", "mode": "fit", "pick": 0},
    {"id": "food-pizza", "src": "openverse", "q": "fresh cheese pizza slices plate", "fb": "margherita pizza closeup", "mode": "fit", "pick": 0},
    {"id": "food-pizza-alt", "src": "openverse", "q": "pepperoni pizza wooden board", "fb": "sliced pizza wood table", "mode": "fit", "pick": 0},
    {"id": "food-burger", "src": "openverse", "q": "hamburger lettuce tomato sesame bun", "fb": "cheeseburger plate closeup", "mode": "fit", "pick": 0},
    {"id": "food-sandwich", "src": "openverse", "q": "fresh club sandwich plate", "fb": "sandwich bread lettuce cheese", "mode": "fit", "pick": 0},
    {"id": "food-rice", "src": "openverse", "q": "steamed white rice bowl", "fb": "cooked white rice bowl", "mode": "fit", "pick": 0},
    {"id": "food-orange-juice", "src": "openverse", "q": "glass of fresh orange juice", "fb": "glass orange juice fruit", "mode": "fit", "pick": 0},
    {"id": "food-water-bottle", "src": "openverse", "q": "reusable water bottle clear", "fb": "water bottle drinking", "mode": "fit", "pick": 0},
    {"id": "food-water-bottle-alt", "src": "openverse", "q": "glass of clear drinking water", "fb": "glass pure drinking water", "mode": "fit", "pick": 0},
    {"id": "food-bread", "src": "openverse", "q": "sliced fresh bread loaf", "fb": "sliced loaf of bread", "mode": "fit", "pick": 0},
    {"id": "food-salad", "src": "openverse", "q": "fresh green vegetable salad bowl", "fb": "garden salad bowl tomatoes", "mode": "fit", "pick": 0},

    # --- TEEN GEAR (10 + 3 alts = 13) ---
    {"id": "gear-headphones", "src": "openverse", "q": "wireless over ear headphones desk", "fb": "over ear headphones closeup", "mode": "fit", "pick": 0},
    {"id": "gear-headphones-alt", "src": "openverse", "q": "black studio headphones", "fb": "headphones music studio", "mode": "fit", "pick": 0},
    {"id": "gear-smartphone", "src": "openverse", "q": "modern smartphone screen wooden desk", "fb": "smartphone mobile phone", "mode": "fit", "pick": 0},
    {"id": "gear-sneakers", "src": "openverse", "q": "running sneakers shoes closeup", "fb": "pair of sneakers athletic shoes", "mode": "fit", "pick": 0},
    {"id": "gear-sneakers-alt", "src": "openverse", "q": "white canvas sneakers pair", "fb": "casual sneakers shoes", "mode": "fit", "pick": 0},
    {"id": "gear-backpack", "src": "openverse", "q": "school backpack bag", "fb": "everyday backpack bag", "mode": "fit", "pick": 0},
    {"id": "gear-backpack-alt", "src": "openverse", "q": "canvas backpack outdoor", "fb": "hiking backpack pack", "mode": "fit", "pick": 0},
    {"id": "gear-soccer-ball", "src": "openverse", "q": "soccer ball grass field", "fb": "football soccer ball grass", "mode": "fit", "pick": 0},
    {"id": "gear-basketball", "src": "openverse", "q": "orange basketball court", "fb": "basketball ball closeup", "mode": "fit", "pick": 0},
    {"id": "gear-laptop", "src": "openverse", "q": "open silver laptop computer desk", "fb": "laptop computer desk", "mode": "fit", "pick": 0},
    {"id": "gear-wristwatch", "src": "openverse", "q": "analog wristwatch leather strap", "fb": "wristwatch closeup dial", "mode": "fit", "pick": 0},
    {"id": "gear-sunglasses", "src": "openverse", "q": "black sunglasses wooden table", "fb": "sunglasses closeup", "mode": "fit", "pick": 0},
    {"id": "gear-hoodie", "src": "openverse", "q": "casual sweatshirt hoodie apparel", "fb": "gray hoodie sweatshirt", "mode": "fit", "pick": 0},

    # --- ANIMALS (8 + 3 alts = 11) ---
    {"id": "ani-dog", "src": "openverse", "q": "golden retriever dog portrait outdoors", "fb": "golden retriever dog grass", "mode": "fit", "pick": 0},
    {"id": "ani-dog-alt", "src": "openverse", "q": "friendly brown dog grass", "fb": "domestic dog portrait", "mode": "fit", "pick": 0},
    {"id": "ani-cat", "src": "openverse", "q": "tabby cat sitting portrait", "fb": "domestic tabby cat", "mode": "fit", "pick": 0},
    {"id": "ani-cat-alt", "src": "openverse", "q": "orange ginger cat closeup", "fb": "ginger house cat", "mode": "fit", "pick": 0},
    {"id": "ani-horse", "src": "openverse", "q": "brown horse green pasture", "fb": "brown horse field", "mode": "fit", "pick": 0},
    {"id": "ani-horse-alt", "src": "openverse", "q": "white horse meadow outdoors", "fb": "horse running pasture", "mode": "fit", "pick": 0},
    {"id": "ani-lion", "src": "openverse", "q": "male african lion portrait", "fb": "Panthera leo male lion", "mode": "fit", "pick": 0},
    {"id": "ani-bird", "src": "openverse", "q": "colorful songbird perched branch", "fb": "small bird on branch", "mode": "fit", "pick": 0},
    {"id": "ani-fish", "src": "openverse", "q": "bright orange clownfish underwater", "fb": "goldfish swimming water", "mode": "fit", "pick": 0},
    {"id": "ani-elephant", "src": "openverse", "q": "african elephant wildlife savanna", "fb": "African bush elephant", "mode": "fit", "pick": 0},
    {"id": "ani-turtle", "src": "openverse", "q": "sea turtle swimming blue water", "fb": "green sea turtle swimming", "mode": "fit", "pick": 0},

    # --- HOUSEHOLD (6 + 2 alts = 8) ---
    {"id": "home-chair", "src": "openverse", "q": "wooden dining chair interior", "fb": "wooden chair room", "mode": "fit", "pick": 0},
    {"id": "home-chair-alt", "src": "openverse", "q": "modern armchair living room", "fb": "armchair living room", "mode": "fit", "pick": 0},
    {"id": "home-bed", "src": "openverse", "q": "neat modern bedroom bed pillows", "fb": "made bed pillows bedroom", "mode": "fit", "pick": 0},
    {"id": "home-table", "src": "openverse", "q": "wooden dining table interior", "fb": "wooden dining table", "mode": "fit", "pick": 0},
    {"id": "home-cup", "src": "openverse", "q": "ceramic coffee mug table", "fb": "ceramic mug cup table", "mode": "fit", "pick": 0},
    {"id": "home-cup-alt", "src": "openverse", "q": "white teacup saucer table", "fb": "white ceramic coffee cup", "mode": "fit", "pick": 0},
    {"id": "home-lamp", "src": "openverse", "q": "modern desk table lamp light", "fb": "table lamp bedside", "mode": "fit", "pick": 0},
    {"id": "home-toothbrush", "src": "openverse", "q": "bamboo toothbrush bathroom", "fb": "toothbrush closeup", "mode": "fit", "pick": 0},

    # --- EMOTIONS (6 REAL HUMAN FACIAL PORTRAITS) ---
    {"id": "emo-happy", "src": "openverse", "q": "happy smiling young person portrait closeup", "fb": "smiling young man portrait", "mode": "portrait", "pick": 0},
    {"id": "emo-calm", "src": "openverse", "q": "peaceful calm relaxed face portrait", "fb": "calm relaxed person portrait", "mode": "portrait", "pick": 0},
    {"id": "emo-sad", "src": "openverse", "q": "sad upset young person face portrait", "fb": "sad expression portrait person", "mode": "portrait", "pick": 0},
    {"id": "emo-angry", "src": "openverse", "q": "angry frustrated face expression portrait", "fb": "angry facial expression person", "mode": "portrait", "pick": 0},
    {"id": "emo-surprised", "src": "openverse", "q": "surprised amazed expression face portrait", "fb": "surprised person face expression", "mode": "portrait", "pick": 0},
    {"id": "emo-tired", "src": "openverse", "q": "tired sleepy yawning person portrait", "fb": "sleepy tired person resting", "mode": "portrait", "pick": 0},

    # --- COUNTING (6 clear countable real object photos, 1..6) ---
    {"id": "count-1", "src": "openverse", "q": "single fresh orange fruit closeup", "fb": "single orange fruit", "mode": "fit", "pick": 0},
    {"id": "count-2", "src": "openverse", "q": "pair of red cherries fruit", "fb": "two red cherries stem", "mode": "fit", "pick": 0},
    {"id": "count-3", "src": "openverse", "q": "yellow tennis balls closeup", "fb": "tennis balls court", "mode": "fit", "pick": 0},
    {"id": "count-4", "src": "openverse", "q": "stack of hardcover books table", "fb": "stack of books wooden table", "mode": "fit", "pick": 0},
    {"id": "count-5", "src": "openverse", "q": "colored pencils row wooden desk", "fb": "colored pencils macro", "mode": "fit", "pick": 0},
    {"id": "count-6", "src": "openverse", "q": "brown chicken eggs carton", "fb": "six eggs carton", "mode": "fit", "pick": 0},

    # --- MONEY (6 REAL US BANKNOTES via Wikimedia Commons, padded cleanly!) ---
    {"id": "money-1", "src": "wikimedia_file", "q": "File:US one dollar bill, obverse, series 2009.jpg", "fb": "US one dollar bill obverse", "mode": "pad", "pick": 0},
    {"id": "money-5", "src": "wikimedia_file", "q": "File:US $5 Series 2006 obverse.jpg", "fb": "US 5 dollar bill obverse", "mode": "pad", "pick": 0},
    {"id": "money-10", "src": "wikimedia_file", "q": "File:US $10 Series 2003 obverse.jpg", "fb": "US 10 dollar bill obverse", "mode": "pad", "pick": 0},
    {"id": "money-20", "src": "wikimedia_file", "q": "File:US $20 Series 2006 Obverse.jpg", "fb": "US 20 dollar bill obverse", "mode": "pad", "pick": 0},
    {"id": "money-50", "src": "wikimedia_file", "q": "File:50 USD Series 2004 Note Front.jpg", "fb": "50 USD note front", "mode": "pad", "pick": 0},
    {"id": "money-100", "src": "wikimedia_file", "q": "File:Obverse of the series 2009 $100 Federal Reserve Note.jpg", "fb": "series 2009 100 Federal Reserve Note", "mode": "pad", "pick": 0},

    # --- SPATIAL PREPOSITIONS (4 clear real-world spatial scenes) ---
    {"id": "spatial-on", "src": "openverse", "q": "book on wooden table closeup", "fb": "coffee cup on wooden table", "mode": "fit", "pick": 0},
    {"id": "spatial-under", "src": "openverse", "q": "cat hiding under chair table", "fb": "cat under chair", "mode": "fit", "pick": 0},
    {"id": "spatial-inside", "src": "openverse", "q": "cat sitting inside cardboard box", "fb": "cat inside cardboard box", "mode": "fit", "pick": 0},
    {"id": "spatial-next-to", "src": "openverse", "q": "coffee cup beside notebook desk", "fb": "cup next to notebook desk", "mode": "fit", "pick": 0},

    # --- SHAPES (6 real-world geometric photos) ---
    {"id": "shape-circle", "src": "openverse", "q": "round wall clock face closeup", "fb": "round analog wall clock", "mode": "fit", "pick": 0},
    {"id": "shape-square", "src": "openverse", "q": "square wooden window frame light", "fb": "square window pane", "mode": "fit", "pick": 0},
    {"id": "shape-triangle", "src": "openverse", "q": "triangular yellow road warning sign", "fb": "triangular road traffic sign", "mode": "fit", "pick": 0},
    {"id": "shape-rectangle", "src": "openverse", "q": "closed rectangular notebook wooden desk", "fb": "hardcover book top view", "mode": "fit", "pick": 0},
    {"id": "shape-star", "src": "openverse", "q": "five pointed starfish beach sand", "fb": "starfish sand closeup", "mode": "fit", "pick": 0},
    {"id": "shape-oval", "src": "openverse", "q": "american football oval ball", "fb": "brown rugby ball oval", "mode": "fit", "pick": 0},

    # --- DAILY ROUTINES (7 dedicated step photos) ---
    {"id": "routine-sink-water", "src": "openverse", "q": "bathroom faucet running clean water sink", "fb": "running water faucet sink", "mode": "fit", "pick": 0},
    {"id": "routine-soap-hands", "src": "openverse", "q": "washing hands with soap bubbles", "fb": "washing hands soap water", "mode": "fit", "pick": 0},
    {"id": "routine-rinse-hands", "src": "openverse", "q": "rinsing hands under tap water", "fb": "hands under running water faucet", "mode": "fit", "pick": 0},
    {"id": "routine-towel", "src": "openverse", "q": "folded clean white cotton towels", "fb": "folded white bath towels", "mode": "fit", "pick": 0},
    {"id": "routine-toothpaste", "src": "openverse", "q": "toothpaste on toothbrush closeup", "fb": "toothbrush with toothpaste", "mode": "fit", "pick": 0},
    {"id": "routine-clothes", "src": "openverse", "q": "folded denim jeans t-shirt stack", "fb": "folded jeans and shirts", "mode": "fit", "pick": 0},
    {"id": "routine-socks", "src": "openverse", "q": "pair of cotton socks folded", "fb": "cotton socks pair", "mode": "fit", "pick": 0},

    # --- AAC DRINKS, PLACES, PEOPLE, ACTIONS & REWARD COVER (15 photos) ---
    {"id": "aac-milk", "src": "openverse", "q": "tall glass fresh white milk", "fb": "glass of milk table", "mode": "fit", "pick": 0},
    {"id": "aac-tea", "src": "openverse", "q": "warm cup of tea mug table", "fb": "cup of hot tea", "mode": "fit", "pick": 0},
    {"id": "place-home", "src": "openverse", "q": "modern suburban house front garden", "fb": "family house exterior garden", "mode": "fit", "pick": 0},
    {"id": "place-school", "src": "openverse", "q": "bright school classroom desks", "fb": "classroom desks chairs", "mode": "fit", "pick": 0},
    {"id": "place-park", "src": "openverse", "q": "green city park walking path trees", "fb": "public park trees footpath", "mode": "fit", "pick": 0},
    {"id": "place-bathroom", "src": "openverse", "q": "clean modern bathroom sink mirror", "fb": "modern bathroom vanity sink", "mode": "fit", "pick": 0},
    {"id": "place-kitchen", "src": "openverse", "q": "bright modern home kitchen counter", "fb": "modern kitchen interior", "mode": "fit", "pick": 0},
    {"id": "person-mom", "src": "openverse", "q": "warm smiling mother woman portrait", "fb": "smiling woman warm portrait", "mode": "portrait", "pick": 0},
    {"id": "person-dad", "src": "openverse", "q": "warm smiling father man portrait", "fb": "smiling man portrait outdoors", "mode": "portrait", "pick": 0},
    {"id": "person-teacher", "src": "openverse", "q": "friendly teacher classroom smiling", "fb": "teacher classroom smiling", "mode": "portrait", "pick": 0},
    {"id": "person-friend", "src": "openverse", "q": "friendly smiling teenager outdoors portrait", "fb": "smiling teenager portrait", "mode": "portrait", "pick": 0},
    {"id": "action-eat", "src": "openverse", "q": "healthy lunch meal plate fork", "fb": "healthy meal plate fork", "mode": "fit", "pick": 0},
    {"id": "action-walk", "src": "openverse", "q": "person walking path nature park", "fb": "walking on park trail", "mode": "fit", "pick": 0},
    {"id": "action-read", "src": "openverse", "q": "open book reading hands wooden table", "fb": "hands reading open book", "mode": "fit", "pick": 0},
    {"id": "reward-kalimba", "src": "openverse", "q": "wooden kalimba thumb piano music", "fb": "kalimba mbira thumb piano", "mode": "fit", "pick": 0},
]


def is_clean_title(title: str, allow_sign: bool = False) -> bool:
    low = (title or "").lower()
    for tok in BAD_TITLE_TOKENS:
        if tok in low:
            return False
    if not allow_sign and ("sign" in low and "design" not in low):
        # allow if query itself is about a sign
        return False
    return True


def openverse_candidates(client: httpx.Client, query: str, allow_sign: bool = False) -> list[dict[str, Any]]:
    params = {
        "q": query,
        "category": "photograph",
        "page_size": 15,
    }
    r = client.get("https://api.openverse.org/v1/images/", params=params, timeout=20)
    if r.status_code == 429:
        time.sleep(3)
        return []
    if r.status_code != 200:
        return []
    results = r.json().get("results", [])

    # Score preferred clean photo providers
    source_rank = {
        "rawpixel": 0,
        "stocksnap": 1,
        "wordpress": 2,
        "flickr": 3,
        "wikimedia": 4,
    }
    good: list[tuple[int, dict[str, Any]]] = []
    for item in results:
        url = item.get("url") or ""
        if not url or url.lower().endswith((".svg", ".gif", ".tif", ".tiff")):
            continue
        w = int(item.get("width") or 0)
        h = int(item.get("height") or 0)
        if w < 380 or h < 280:
            continue
        aspect = w / max(h, 1)
        if aspect < 0.55 or aspect > 2.4:
            continue
        title = item.get("title") or ""
        if not is_clean_title(title, allow_sign=allow_sign):
            continue
        src = (item.get("source") or "").lower()
        rank = source_rank.get(src, 5)
        # Prefer landscape slightly for 4:3 cards
        landscape_bonus = 0 if aspect >= 1.0 else 2
        good.append((rank * 10 + landscape_bonus, {"url": url, "title": title, "source": f"openverse:{src}"}))

    good.sort(key=lambda x: x[0])
    return [x[1] for x in good]


def wikimedia_file_url(client: httpx.Client, title: str) -> list[dict[str, Any]]:
    r = client.get(
        "https://commons.wikimedia.org/w/api.php",
        params={
            "action": "query",
            "titles": title,
            "prop": "imageinfo",
            "iiprop": "url|mime|size",
            "iiurlwidth": 960,
            "format": "json",
        },
        timeout=20,
    )
    if r.status_code != 200:
        return []
    pages = r.json().get("query", {}).get("pages", {})
    out: list[dict[str, Any]] = []
    for p in pages.values():
        if "missing" in p:
            continue
        ii = (p.get("imageinfo") or [{}])[0]
        mime = ii.get("mime", "")
        if not mime.startswith("image/") or "svg" in mime or "gif" in mime:
            continue
        url = ii.get("thumburl") or ii.get("url")
        if url:
            out.append({"url": url, "title": p.get("title", title), "source": "wikimedia_file"})
    return out


def wikimedia_search_candidates(client: httpx.Client, query: str, allow_sign: bool = False) -> list[dict[str, Any]]:
    r = client.get(
        "https://commons.wikimedia.org/w/api.php",
        params={
            "action": "query",
            "generator": "search",
            "gsrsearch": f"filetype:bitmap {query}",
            "gsrnamespace": 6,
            "gsrlimit": 12,
            "prop": "imageinfo",
            "iiprop": "url|mime|size",
            "iiurlwidth": 960,
            "format": "json",
        },
        timeout=20,
    )
    if r.status_code != 200:
        return []
    pages = r.json().get("query", {}).get("pages", {})
    out: list[dict[str, Any]] = []
    for p in sorted(pages.values(), key=lambda x: x.get("index", 999)):
        ii = (p.get("imageinfo") or [{}])[0]
        mime = ii.get("mime", "")
        if mime not in ("image/jpeg", "image/png", "image/webp"):
            continue
        w = int(ii.get("width") or 0)
        h = int(ii.get("height") or 0)
        if w < 380 or h < 240:
            continue
        title = p.get("title") or ""
        if not is_clean_title(title, allow_sign=allow_sign):
            continue
        url = ii.get("thumburl") or ii.get("url")
        if url:
            out.append({"url": url, "title": title, "source": "wikimedia_search"})
    return out


def download_and_save(client: httpx.Client, url: str, dest: Path, mode: str) -> tuple[bool, str]:
    try:
        r = client.get(url, follow_redirects=True, timeout=25)
        if r.status_code != 200:
            return False, f"HTTP {r.status_code}"
        if len(r.content) < 4000:
            return False, f"Too small raw bytes ({len(r.content)})"
        with Image.open(io.BytesIO(r.content)) as im:
            im = ImageOps.exif_transpose(im)
            if im.mode in ("RGBA", "LA", "P"):
                rgba = im.convert("RGBA")
                bg = Image.new("RGBA", rgba.size, PAD_BG + (255,))
                bg.paste(rgba, mask=rgba.split()[3])
                im = bg.convert("RGB")
            else:
                im = im.convert("RGB")

            if im.width < 200 or im.height < 160:
                return False, f"Low resolution ({im.width}x{im.height})"

            if mode == "pad":
                # Keep full banknote/object intact with subtle warm margin
                inner = ImageOps.contain(im, (600, 440), method=Image.Resampling.LANCZOS)
                canvas = Image.new("RGB", TARGET_SIZE, PAD_BG)
                offset = ((TARGET_SIZE[0] - inner.width) // 2, (TARGET_SIZE[1] - inner.height) // 2)
                canvas.paste(inner, offset)
                out_im = canvas
            elif mode == "portrait":
                out_im = ImageOps.fit(im, TARGET_SIZE, method=Image.Resampling.LANCZOS, centering=(0.5, 0.25))
            else:
                out_im = ImageOps.fit(im, TARGET_SIZE, method=Image.Resampling.LANCZOS, centering=(0.5, 0.5))

            out_im.save(dest, format="JPEG", quality=86, optimize=True)

        # Verify written JPEG cleanly opens and passes Pillow verify
        with Image.open(dest) as verify_im:
            verify_im.verify()
        size = dest.stat().st_size
        if size < 5000:
            dest.unlink(missing_ok=True)
            return False, f"Saved JPEG too small ({size} bytes)"
        return True, f"{size} bytes"
    except Exception as exc:
        dest.unlink(missing_ok=True)
        return False, str(exc)


def fetch_one(
    client: httpx.Client,
    spec: dict[str, Any],
    used_urls: set[str],
) -> dict[str, Any]:
    pid = spec["id"]
    dest = OUT_PHOTO_DIR / f"{pid}.jpg"
    allow_sign = "sign" in spec["q"].lower()

    candidates: list[dict[str, Any]] = []
    if spec["src"] == "wikimedia_file":
        candidates.extend(wikimedia_file_url(client, spec["q"]))
        candidates.extend(wikimedia_search_candidates(client, spec["fb"], allow_sign=allow_sign))
    elif spec["src"] == "wikimedia_search":
        candidates.extend(wikimedia_search_candidates(client, spec["q"], allow_sign=allow_sign))
        candidates.extend(openverse_candidates(client, spec["fb"], allow_sign=allow_sign))
    else:
        candidates.extend(openverse_candidates(client, spec["q"], allow_sign=allow_sign))
        candidates.extend(wikimedia_search_candidates(client, spec["fb"], allow_sign=allow_sign))

    pick_offset = int(spec.get("pick", 0))
    tried = 0
    for idx, cand in enumerate(candidates):
        if idx < pick_offset:
            continue
        url = cand["url"]
        if url in used_urls:
            continue
        tried += 1
        ok, msg = download_and_save(client, url, dest, spec["mode"])
        if ok:
            used_urls.add(url)
            return {
                "id": pid,
                "ok": True,
                "source": cand["source"],
                "title": cand["title"],
                "url": url,
                "info": msg,
            }
        if tried >= 8:
            break

    return {"id": pid, "ok": False, "error": f"Exhausted {len(candidates)} candidates"}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true", help="Re-download all photos")
    parser.add_argument("--only", nargs="*", help="Only fetch these specific photo IDs")
    args = parser.parse_args()

    OUT_PHOTO_DIR.mkdir(parents=True, exist_ok=True)
    TRACKER_PATH.parent.mkdir(parents=True, exist_ok=True)

    existing_meta: dict[str, Any] = {}
    if TRACKER_PATH.exists():
        try:
            existing_meta = json.loads(TRACKER_PATH.read_text(encoding="utf-8"))
        except Exception:
            existing_meta = {}

    used_urls: set[str] = {
        v["url"] for v in existing_meta.values() if isinstance(v, dict) and v.get("url")
    }

    only_set = set(args.only) if args.only else None
    specs_to_run = [s for s in PHOTO_SPECS if (only_set is None or s["id"] in only_set)]

    succeeded = 0
    skipped = 0
    failed: list[str] = []

    with httpx.Client(headers=HEADERS, http2=False) as client:
        for idx, spec in enumerate(specs_to_run, 1):
            pid = spec["id"]
            dest = OUT_PHOTO_DIR / f"{pid}.jpg"
            if dest.exists() and not args.force and only_set is None:
                try:
                    with Image.open(dest) as im:
                        im.verify()
                    if dest.stat().st_size > 5000:
                        skipped += 1
                        continue
                except Exception:
                    pass

            # Remove old URL from used_urls when re-fetching explicitly
            if pid in existing_meta and existing_meta[pid].get("url"):
                used_urls.discard(existing_meta[pid]["url"])

            res = fetch_one(client, spec, used_urls)
            if res["ok"]:
                succeeded += 1
                existing_meta[pid] = res
                print(f"[{idx:03d}/{len(specs_to_run):03d}] OK   {pid:24s} ({res['source']}, {res['info']}) - {res['title'][:55]}")
            else:
                failed.append(f"{pid}: {res['error']}")
                print(f"[{idx:03d}/{len(specs_to_run):03d}] FAIL {pid:24s} -> {res['error']}")

            # Stay comfortably below Openverse 100 req/min burst rate limit
            if spec["src"] == "openverse":
                time.sleep(0.55)
            else:
                time.sleep(0.15)

    TRACKER_PATH.write_text(json.dumps(existing_meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nDone! Succeeded: {succeeded}, Skipped existing: {skipped}, Failed: {len(failed)}")
    if failed:
        print("Failures:")
        for f_err in failed:
            print(" ", f_err)
        sys.exit(1)


if __name__ == "__main__":
    main()
