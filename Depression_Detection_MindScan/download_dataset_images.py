y"""
download_dataset_images.py — Auto-download face expression images for MindScan AI.

Downloads royalty-free face images from the web into:
  dataset_images/depressed/  — sad, crying, hopeless, grieving faces
  dataset_images/normal/     — happy, smiling, calm, neutral faces

Uses DuckDuckGo image search (no API key required).
Images are validated (must be valid RGB images, min 80x80 px) before saving.
"""

import os
import time
import hashlib
import requests
from PIL import Image
from io import BytesIO

try:
    from duckduckgo_search import DDGS
except ImportError:
    print("ERROR: Run: pip install duckduckgo_search")
    exit(1)

# ── Config ────────────────────────────────────────────────────────────────────
DEPRESSED_DIR = "dataset_images/depressed"
NORMAL_DIR    = "dataset_images/normal"
TARGET_EACH   = 60   # aim for this many NEW images per class

os.makedirs(DEPRESSED_DIR, exist_ok=True)
os.makedirs(NORMAL_DIR,    exist_ok=True)

# ── Search queries ─────────────────────────────────────────────────────────────
# Many queries per class so we get diverse images and avoid duplicates
DEPRESSED_QUERIES = [
    "sad person crying face closeup",
    "depressed person alone face portrait",
    "grief sadness face emotion",
    "person crying tears face",
    "hopeless sad woman face",
    "sad man face portrait",
    "lonely depressed teenager face",
    "sorrow grief person face closeup",
    "mental health depression sad face",
    "unhappy person face portrait",
    "crying woman tears closeup face",
    "sad child face portrait",
    "anxious worried face person",
    "exhausted tired sad face",
    "despair hopeless face person",
]

NORMAL_QUERIES = [
    "happy smiling person face portrait",
    "cheerful woman smiling face",
    "happy man portrait smile",
    "joyful person laughing face",
    "confident happy teenager face",
    "positive emotion smiling face closeup",
    "excited happy face person",
    "content peaceful calm face",
    "genuine smile face portrait",
    "happy child smiling face",
    "joyful laughing woman face",
    "bright smile happy person",
    "energetic happy face person",
    "elated happy face portrait",
    "optimistic smiling face person",
]

# ── Helpers ───────────────────────────────────────────────────────────────────

def existing_count(folder):
    return len([f for f in os.listdir(folder)
                if f.lower().endswith(('.jpg', '.jpeg', '.png', '.webp'))])

def image_hash(data: bytes) -> str:
    return hashlib.md5(data).hexdigest()

def is_valid_image(data: bytes, min_size=80) -> bool:
    """Return True if data is a valid RGB image of at least min_size x min_size."""
    try:
        img = Image.open(BytesIO(data)).convert('RGB')
        w, h = img.size
        return w >= min_size and h >= min_size
    except Exception:
        return False

def download_images(queries, save_dir, target, label):
    """Download up to `target` NEW images for `label` class."""
    already   = existing_count(save_dir)
    needed    = max(0, target - already)
    print(f"\n{'='*60}")
    print(f"  Class: {label.upper()}")
    print(f"  Already have: {already}  |  Needed: {needed}  |  Target: {target}")
    print(f"{'='*60}")

    if needed == 0:
        print("  Already at target. Skipping.")
        return 0

    seen_hashes = set()
    downloaded  = 0
    skipped     = 0
    q_idx       = 0

    headers = {
        'User-Agent': (
            'Mozilla/5.0 (Windows NT 10.0; Win64; x64) '
            'AppleWebKit/537.36 (KHTML, like Gecko) '
            'Chrome/120.0.0.0 Safari/537.36'
        )
    }

    while downloaded < needed and q_idx < len(queries):
        query     = queries[q_idx]
        q_idx    += 1
        per_query = min(needed - downloaded + 5, 20)  # fetch a few extra for failures

        print(f"\n  Query: \"{query}\" (want {per_query} results)")

        try:
            with DDGS() as ddgs:
                results = list(ddgs.images(
                    keywords=query,
                    max_results=per_query,
                    type_image='photo',
                    size='medium',
                ))
        except Exception as e:
            print(f"  DDG search error: {e}. Waiting 5s and retrying...")
            time.sleep(5)
            try:
                with DDGS() as ddgs:
                    results = list(ddgs.images(keywords=query, max_results=per_query))
            except Exception as e2:
                print(f"  Second attempt failed: {e2}. Skipping query.")
                continue

        for r in results:
            if downloaded >= needed:
                break

            url = r.get('image', '')
            if not url or not url.startswith('http'):
                continue

            try:
                resp = requests.get(url, timeout=8, headers=headers, stream=True)
                if resp.status_code != 200:
                    skipped += 1
                    continue

                data = resp.content
                if len(data) < 5000:          # too small → likely placeholder
                    skipped += 1
                    continue

                h = image_hash(data)
                if h in seen_hashes:           # exact duplicate
                    skipped += 1
                    continue
                seen_hashes.add(h)

                if not is_valid_image(data):   # corrupt or too tiny
                    skipped += 1
                    continue

                # Determine extension
                ct  = resp.headers.get('Content-Type', '')
                ext = '.jpg'
                if 'png' in ct:
                    ext = '.png'
                elif 'webp' in ct:
                    ext = '.jpg'   # convert webp to jpg on save

                # Convert + resize to uniform 224×224 for consistency
                img      = Image.open(BytesIO(data)).convert('RGB')
                img      = img.resize((224, 224), Image.LANCZOS)
                filename = f"{label}_{already + downloaded + 1:04d}{ext}"
                filepath = os.path.join(save_dir, filename)
                img.save(filepath, quality=90)

                downloaded += 1
                print(f"  [{downloaded:>3}/{needed}] Saved: {filename}  ({img.width}x{img.height})")

            except requests.exceptions.Timeout:
                skipped += 1
            except Exception as e:
                skipped += 1

        # Small delay between queries to avoid rate limiting
        time.sleep(2)

    print(f"\n  Done: downloaded {downloaded}, skipped/failed {skipped}")
    print(f"  Total in folder: {existing_count(save_dir)}")
    return downloaded


# ── Main ──────────────────────────────────────────────────────────────────────
if __name__ == '__main__':
    print("MindScan AI — Automatic Dataset Builder")
    print("Downloads royalty-free face expression images via DuckDuckGo")
    print()

    dep_n = download_images(DEPRESSED_QUERIES, DEPRESSED_DIR, TARGET_EACH, "depressed")
    nrm_n = download_images(NORMAL_QUERIES,    NORMAL_DIR,    TARGET_EACH, "normal")

    print("\n" + "="*60)
    print("  DOWNLOAD COMPLETE")
    print(f"  Depressed images : {existing_count(DEPRESSED_DIR)}")
    print(f"  Normal images    : {existing_count(NORMAL_DIR)}")
    print("="*60)
    print()
    print("Next step: Run train_image_model.py to retrain the visual model.")
    print("  python train_image_model.py")
