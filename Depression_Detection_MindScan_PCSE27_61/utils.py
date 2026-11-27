# utils.py
# Text preprocessing and image feature extraction.
#
# For text: we expand contractions and strip punctuation while keeping negation words
# intact (important — "not sad" should not be treated the same as "sad").
#
# For images: instead of just measuring brightness (which was the original bug),
# we extract 40 visual features across 7 categories:
#   1. Brightness
#   2. Colour psychology (saturation, warm/cool tones)
#   3. Contrast
#   4. Texture and sharpness
#   5. Spatial composition (centre vs corners)
#   6. Histogram shape
#   7. Channel imbalance (sepia, cyan shifts)

import os
import re
import string
import numpy as np
from PIL import Image, ImageStat, ImageFilter, ImageEnhance
import joblib

# common contractions — we expand these before feeding text to the model
# this helps the TF-IDF vectorizer treat "can't" and "cannot" as the same
CONTRACTIONS = {
    "can't": "cannot",  "cant": "cannot",   "won't": "will not",
    "don't": "do not",  "dont": "do not",   "doesn't": "does not",
    "didn't": "did not", "couldn't": "could not", "wouldn't": "would not",
    "shouldn't": "should not",
    "i'm": "i am",  "im": "i am",  "i've": "i have",
    "i'll": "i will", "i'd": "i would",
    "it's": "it is", "that's": "that is", "there's": "there is",
    "they're": "they are", "we're": "we are", "you're": "you are",
    "isn't": "is not", "aren't": "are not",
    "wasn't": "was not", "weren't": "were not",
    "haven't": "have not", "hasn't": "has not", "hadn't": "had not",
    "wanna": "want to", "gonna": "going to", "gotta": "got to",
}


def preprocess_text(text):
    """
    Clean text for the model. Lowercases, expands contractions, removes punctuation.
    We keep negation words (not, cannot, etc.) because they flip the meaning.
    """
    if not isinstance(text, str):
        return ""
    text = text.lower().replace('\u2019', "'").replace('\u2018', "'").replace('`', "'")
    for contraction, expanded in CONTRACTIONS.items():
        text = re.sub(r'\b' + re.escape(contraction) + r'\b', expanded, text)
    text = text.translate(str.maketrans('', '', string.punctuation))
    text = re.sub(r'\s+', ' ', text).strip()
    return text


# ---
# Image feature extraction
# ---

def _rgb_to_hsv(r, g, b):
    """Simple RGB to HSV conversion. Inputs are 0-255, outputs H: 0-360, S/V: 0-1."""
    r, g, b = r / 255.0, g / 255.0, b / 255.0
    cmax, cmin = max(r, g, b), min(r, g, b)
    delta = cmax - cmin
    v = cmax
    s = 0.0 if cmax == 0 else delta / cmax
    if delta == 0:
        h = 0.0
    elif cmax == r:
        h = 60 * (((g - b) / delta) % 6)
    elif cmax == g:
        h = 60 * (((b - r) / delta) + 2)
    else:
        h = 60 * (((r - g) / delta) + 4)
    return h, s, v


def extract_image_features(img_path):
    """
    Extract a 40-dimensional feature vector from an image.
    Each feature category captures a different visual cue associated with
    depressive aesthetics (dark, desaturated, blurry, cold-toned images).

    Returns numpy array of shape (40,) or None if the image can't be read.
    """
    try:
        img_orig = Image.open(img_path).convert('RGB')
        img = img_orig.resize((128, 128), Image.LANCZOS)
        arr = np.array(img, dtype=np.float32)  # (128, 128, 3)

        R, G, B = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]

        # 1. Brightness features (5)
        mean_brightness   = float(np.mean((R + G + B) / 3.0))
        median_brightness = float(np.median((R + G + B) / 3.0))
        brightness_std    = float(np.std((R + G + B) / 3.0))
        luminance         = float(np.mean(0.299 * R + 0.587 * G + 0.114 * B))  # ITU-R formula
        dark_pixel_ratio  = float(np.mean((R + G + B) / 3.0 < 80))

        # 2. Colour psychology features (8)
        # saturation map — we only sample every 4th column to keep it fast
        sat_map = np.zeros_like(R)
        for i in range(arr.shape[0]):
            for j in range(0, arr.shape[1], 4):
                _, s, _ = _rgb_to_hsv(arr[i, j, 0], arr[i, j, 1], arr[i, j, 2])
                sat_map[i, j] = s
        mean_saturation = float(np.mean(sat_map[sat_map > 0]) if np.any(sat_map > 0) else 0)
        low_sat_ratio   = float(np.mean(sat_map < 0.15))  # ratio of nearly-greyscale pixels

        warm_score = float(np.mean(R) - np.mean(B))  # positive = warm, negative = cold
        red_ratio  = float(np.mean(R) / (np.mean(G) + np.mean(B) + 1e-5))
        blue_ratio = float(np.mean(B) / (np.mean(R) + np.mean(G) + 1e-5))

        rg_diff, rb_diff, gb_diff = np.abs(R - G), np.abs(R - B), np.abs(G - B)
        grey_ratio = float(np.mean((rg_diff < 20) & (rb_diff < 20) & (gb_diff < 20)))

        cold_index  = float(np.mean(B - R))
        muted_ratio = float(np.mean(
            (np.maximum(R, np.maximum(G, B)) - np.minimum(R, np.minimum(G, B))) < 40
        ))

        # 3. Contrast features (5)
        contrast_r = float(np.std(R))
        contrast_g = float(np.std(G))
        contrast_b = float(np.std(B))
        overall_contrast = float((contrast_r + contrast_g + contrast_b) / 3.0)
        dynamic_range    = float(np.percentile(arr, 95) - np.percentile(arr, 5))

        # 4. Texture / sharpness features (5)
        # Laplacian variance — higher = sharper, lower = blurry/low energy
        grey_img = img.convert('L')
        grey_arr = np.array(grey_img, dtype=np.float32)
        lap = (
            np.roll(grey_arr, 1, 0) + np.roll(grey_arr, -1, 0) +
            np.roll(grey_arr, 1, 1) + np.roll(grey_arr, -1, 1) -
            4 * grey_arr
        )
        sharpness          = float(np.var(lap))
        edge_density       = float(np.mean(np.abs(lap) > 15))
        texture_mean       = float(np.mean(np.abs(lap)))
        texture_std        = float(np.std(np.abs(lap)))
        texture_uniformity = float(1.0 / (1.0 + sharpness / 1000.0))  # high = flat/uniform

        # 5. Spatial / composition features (7)
        h, w = arr.shape[:2]
        centre_region  = arr[h//4 : 3*h//4, w//4 : 3*w//4]
        corner_regions = np.concatenate([
            arr[:h//4,   :w//4].reshape(-1, 3),
            arr[:h//4,  3*w//4:].reshape(-1, 3),
            arr[3*h//4:,  :w//4].reshape(-1, 3),
            arr[3*h//4:, 3*w//4:].reshape(-1, 3),
        ])

        centre_brightness = float(np.mean(centre_region))
        corner_brightness = float(np.mean(corner_regions))
        centre_vs_corner  = float(centre_brightness - corner_brightness)

        # left-right symmetry — very low symmetry can indicate chaos/distress aesthetics
        left_half  = arr[:, :w//2]
        right_half = np.flip(arr[:, w//2:], axis=1)
        min_w      = min(left_half.shape[1], right_half.shape[1])
        symmetry_score = float(
            1.0 - np.mean(np.abs(left_half[:, :min_w] - right_half[:, :min_w])) / 255.0
        )

        upper_brightness  = float(np.mean(arr[:h//2]))
        lower_brightness  = float(np.mean(arr[h//2:]))
        upper_lower_ratio = float(upper_brightness / (lower_brightness + 1e-5))

        # vignette effect (dark corners) — common in sad/moody photography
        corner_dark_ratio = float(np.mean(
            (corner_regions[:, 0] + corner_regions[:, 1] + corner_regions[:, 2]) / 3.0 < 80
        ))

        # 6. Histogram features (5)
        grey_flat = grey_arr.flatten()
        hist, _   = np.histogram(grey_flat, bins=8, range=(0, 256))
        hist_norm = hist / hist.sum()

        dark_bin_mass  = float(hist_norm[:4].sum())  # pixel mass in lower half of range
        light_bin_mass = float(hist_norm[4:].sum())

        # Shannon entropy — low entropy = monotone/depressive image
        eps     = 1e-9
        entropy = float(-np.sum(hist_norm * np.log(hist_norm + eps)))

        intensity_mean = float(np.mean(grey_flat))
        intensity_std  = float(np.std(grey_flat) + 1e-5)
        intensity_skew = float(np.mean(((grey_flat - intensity_mean) / intensity_std) ** 3))
        bimodality     = float(hist_norm[:3].sum() * hist_norm[5:].sum())

        # 7. Channel imbalance features (5)
        rg_imbalance = float(np.mean(np.abs(R - G)))
        rb_imbalance = float(np.mean(np.abs(R - B)))
        gb_imbalance = float(np.mean(np.abs(G - B)))
        sepia_score  = float(np.mean(R > G) * np.mean(G > B))  # classic R>G>B sepia pattern
        cyan_score   = float(np.mean((G + B) / 2.0 > R + 15))

        # assemble the final 40-dim vector (normalized to 0-1)
        features = np.array([
            # brightness (5)
            mean_brightness / 255.0, median_brightness / 255.0,
            brightness_std / 128.0,  luminance / 255.0, dark_pixel_ratio,
            # colour psychology (8)
            mean_saturation, low_sat_ratio, warm_score / 128.0,
            red_ratio, blue_ratio, grey_ratio, cold_index / 128.0, muted_ratio,
            # contrast (5)
            contrast_r / 128.0, contrast_g / 128.0, contrast_b / 128.0,
            overall_contrast / 128.0, dynamic_range / 255.0,
            # texture/sharpness (5)
            min(sharpness / 5000.0, 1.0), edge_density,
            texture_mean / 50.0, texture_std / 50.0, texture_uniformity,
            # spatial/composition (7)
            centre_brightness / 255.0, corner_brightness / 255.0,
            centre_vs_corner / 128.0, symmetry_score,
            upper_brightness / 255.0, lower_brightness / 255.0, corner_dark_ratio,
            # histogram (5)
            dark_bin_mass, light_bin_mass, min(entropy / 3.0, 1.0),
            min(max(intensity_skew + 3, 0) / 6.0, 1.0), bimodality * 4.0,
            # channel imbalance (5)
            rg_imbalance / 128.0, rb_imbalance / 128.0, gb_imbalance / 128.0,
            sepia_score, cyan_score,
        ], dtype=np.float32)

        return np.clip(features, 0.0, 1.0)

    except Exception as e:
        print(f"Feature extraction error: {e}")
        return None


def process_image(img_path):
    """
    Returns a depression probability score (0 = normal, 1 = depressed) for an image.

    We always compute the heuristic score as a baseline. If a trained ML model exists,
    we blend it in based on how reliable the model was during training.
    This way, even with a small dataset, the system gives reasonable results.
    """
    if not img_path or not os.path.exists(img_path):
        return None

    try:
        heuristic_score = _heuristic_image_score(img_path)

        gb_model_path = os.path.join('models', 'image_gb_model.pkl')
        scaler_path   = os.path.join('models', 'image_scaler.pkl')
        meta_path     = os.path.join('models', 'image_model_meta.json')
        rf_model_path = os.path.join('models', 'image_rf_model.pkl')

        # option 1: use the Gradient Boosting model with the full 40-feature vector
        if os.path.exists(gb_model_path) and os.path.exists(scaler_path):
            features = extract_image_features(img_path)
            if features is not None:
                scaler = joblib.load(scaler_path)
                model  = joblib.load(gb_model_path)
                scaled = scaler.transform(features.reshape(1, -1))
                proba  = model.predict_proba(scaled)[0]
                classes = list(model.classes_)

                dep_idx  = classes.index(0) if 0 in classes else 0
                ml_score = float(proba[dep_idx])

                # reliability from training metadata — determines how much we trust the ML model
                reliability = 0.5
                if os.path.exists(meta_path):
                    try:
                        with open(meta_path) as f:
                            import json as _json
                            meta = _json.load(f)
                        reliability = float(meta.get('reliability', 0.5))
                    except Exception:
                        pass

                # blend: more reliable model → more weight on ML, less on heuristic
                ml_weight = min(reliability, 0.85)
                final     = ml_weight * ml_score + (1.0 - ml_weight) * heuristic_score
                return float(np.clip(final, 0.02, 0.98))

        # option 2: legacy random forest model (simple pixel features)
        if os.path.exists(rf_model_path):
            img     = Image.open(img_path).convert('RGB').resize((64, 64))
            img_arr = np.array(img).flatten() / 255.0
            model   = joblib.load(rf_model_path)
            proba   = model.predict_proba([img_arr])[0]
            ml_score = float(proba[0])
            # legacy model is less accurate, so we give it less weight
            final   = 0.40 * ml_score + 0.60 * heuristic_score
            return float(np.clip(final, 0.02, 0.98))

        # option 3: no model trained yet, just use the heuristic
        return heuristic_score

    except Exception as e:
        print(f"process_image error: {e}")
        return 0.5


def _heuristic_image_score(img_path):
    """
    Visual heuristic that scores an image based on 9 sub-scores, each weighted.
    Returns a value 0.0 (normal) to 1.0 (depressive visual cues).

    This is our fallback when the ML model isn't trained yet,
    and it's also used to anchor the ML predictions.
    """
    try:
        features = extract_image_features(img_path)
        if features is None:
            return 0.5

        (mean_b, med_b, std_b, lum, dark_px,
         mean_sat, low_sat_r, warm, red_r, blue_r,
         grey_r, cold_idx, muted_r,
         con_r, con_g, con_b, overall_con, dyn_range,
         sharp, edge_dens, tex_mean, tex_std, tex_unif,
         cen_b, cor_b, cvc, sym, up_b, lo_b, cor_dk,
         dark_mass, light_mass, ent, skew, bimod,
         rg_imb, rb_imb, gb_imb, sepia, cyan
         ) = features

        # each sub-score: 1.0 = depressive visual cue, 0.0 = positive/neutral
        scores = {
            'brightness':    1.0 - lum,                        # dark = more depressive
            'saturation':    1.0 - mean_sat,                   # desaturated = more depressive
            'cool_tone':     max(0.0, -warm + 0.5),            # cold/blue tones
            'grey':          grey_r,                           # greyscale-ish
            'low_contrast':  1.0 - min(overall_con * 2, 1.0), # flat image
            'dark_corners':  cor_dk,                           # vignette effect
            'blurry':        tex_unif,                         # low sharpness/energy
            'dark_mass':     dark_mass,                        # pixel mass in dark bins
            'entropy_inv':   1.0 - min(ent, 1.0),             # low entropy = monotone
        }
        weights = {
            'brightness':   0.22,
            'saturation':   0.20,
            'cool_tone':    0.12,
            'grey':         0.10,
            'low_contrast': 0.10,
            'dark_corners': 0.08,
            'blurry':       0.08,
            'dark_mass':    0.06,
            'entropy_inv':  0.04,
        }

        final = sum(weights[k] * scores[k] for k in weights)
        # slight calibration so truly neutral images score around 0.45
        final = float(np.clip(final * 1.15 - 0.05, 0.05, 0.95))
        return final

    except Exception as e:
        print(f"Heuristic image score error: {e}")
        return 0.5
