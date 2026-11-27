# app.py
# Flask backend for the depression detection system.
# Handles all routes: prediction, training, user management, MoodFeed, batch analysis.

from flask import Flask, request, jsonify, render_template
import os
import sys
import re
import threading
import json
import pandas as pd
from werkzeug.utils import secure_filename

from model import train_model, predict_depression
from database import (init_db, save_prediction, get_all_predictions,
                      get_dashboard_stats, delete_prediction, clear_history,
                      add_user, get_all_users, save_user_post, get_user_posts,
                      get_group_stats, delete_user)

app = Flask(__name__)

# basic config
UPLOAD_FOLDER = 'uploads'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config['UPLOAD_FOLDER']      = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 200 * 1024 * 1024  # 200 MB limit

ALLOWED_EXTENSIONS_CSV = {'csv'}
ALLOWED_EXTENSIONS_IMG = {'png', 'jpg', 'jpeg'}

# init the database on startup
init_db()

# training state — shared between the background thread and the status endpoint
_train_state = {'status': 'idle', 'message': '', 'progress': 0, 'comparison': None}
_train_lock  = threading.Lock()

# same idea but for image model training
_img_train_state = {'status': 'idle', 'message': '', 'accuracy': None, 'f1': None, 'best_model': None}
_img_train_lock  = threading.Lock()


def allowed_file(filename, exts):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in exts


@app.errorhandler(413)
def too_large(error):
    return jsonify({'success': False, 'message': 'File too large. Maximum 200 MB.'}), 413


# ---
# Page routes — just render templates
# ---

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/dashboard')
def dashboard():
    return render_template('dashboard.html')

@app.route('/history')
def history():
    return render_template('history.html')

@app.route('/batch')
def batch():
    return render_template('batch.html')


# ---
# Dataset upload
# ---

@app.route('/upload', methods=['POST'])
def upload_dataset():
    if 'file' not in request.files:
        return jsonify({'success': False, 'message': 'No file part'}), 400

    file = request.files['file']
    if file.filename == '':
        return jsonify({'success': False, 'message': 'No file selected'}), 400

    if file and allowed_file(file.filename, ALLOWED_EXTENSIONS_CSV):
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        return jsonify({'success': True, 'message': 'Dataset uploaded successfully.',
                        'filepath': filepath}), 200

    return jsonify({'success': False, 'message': 'Invalid file type. Only CSV allowed.'}), 400


# ---
# Text model training
# We run this in a background thread so the browser doesn't time out.
# The /train/status endpoint lets the frontend poll progress.
# ---

def _run_training(filepath):
    global _train_state
    with _train_lock:
        _train_state = {'status': 'running', 'message': 'Preprocessing dataset…',
                        'progress': 10, 'comparison': None}
    try:
        success, message, comparison_data = train_model(filepath)
        with _train_lock:
            if success:
                _train_state = {'status': 'done', 'message': message,
                                'progress': 100, 'comparison': comparison_data}
            else:
                _train_state = {'status': 'error', 'message': message,
                                'progress': 0, 'comparison': None}
    except Exception as e:
        with _train_lock:
            _train_state = {'status': 'error', 'message': str(e),
                            'progress': 0, 'comparison': None}


@app.route('/train', methods=['POST'])
def train():
    global _train_state
    with _train_lock:
        if _train_state['status'] == 'running':
            return jsonify({'success': False, 'message': 'Training already in progress.'}), 429

    data = request.json
    if not isinstance(data, dict):
        return jsonify({'success': False, 'message': 'Invalid request.'}), 400

    filepath = data.get('filepath')
    if not filepath or not os.path.exists(filepath):
        return jsonify({'success': False, 'message': 'Dataset not found. Please upload again.'}), 400

    with _train_lock:
        _train_state = {'status': 'running', 'message': 'Starting training…',
                        'progress': 5, 'comparison': None}

    t = threading.Thread(target=_run_training, args=(filepath,), daemon=True)
    t.start()
    return jsonify({'success': True, 'message': 'Training started in background.'}), 200


@app.route('/train/status', methods=['GET'])
def train_status():
    with _train_lock:
        state = dict(_train_state)
    return jsonify(state), 200


@app.route('/model/comparison', methods=['GET'])
def model_comparison():
    comp_path = os.path.join('models', 'model_comparison.json')
    if not os.path.exists(comp_path):
        return jsonify({'success': False,
                        'message': 'No comparison data yet. Train a model first.'}), 404
    with open(comp_path) as f:
        data = json.load(f)
    return jsonify({'success': True, 'data': data}), 200


# ---
# Image model training
# This calls train_image_model.py as a subprocess because the visual model
# is a separate pipeline (Gradient Boosting + SVM on 40 image features).
# ---

def _run_image_training():
    import subprocess
    global _img_train_state
    with _img_train_lock:
        _img_train_state = {'status': 'running',
                            'message': 'Extracting visual features from images…',
                            'accuracy': None, 'f1': None, 'best_model': None}
    try:
        python_exe = sys.executable
        result = subprocess.run(
            [python_exe, 'train_image_model.py'],
            capture_output=True, text=True, timeout=300
        )
        output = result.stdout + result.stderr

        if result.returncode == 0:
            # pull the key numbers out of the stdout
            acc_m  = re.search(r'Best F1 score\s*:\s*([\d.]+)%', output)
            best_m = re.search(r'Best model\s*:\s*(\S+)', output)
            acc_m2 = re.search(r'Accuracy\s*:\s*([\d.]+)%', output)
            f1_val  = float(acc_m.group(1))  / 100 if acc_m  else None
            acc_val = float(acc_m2.group(1)) / 100 if acc_m2 else None
            bm_val  = best_m.group(1) if best_m else 'Unknown'
            with _img_train_lock:
                _img_train_state = {
                    'status':     'done',
                    'message':    output.strip()[-600:],
                    'accuracy':   acc_val,
                    'f1':         f1_val,
                    'best_model': bm_val,
                }
        else:
            err = (result.stderr or output or 'Unknown error')[-400:]
            with _img_train_lock:
                _img_train_state = {'status': 'error', 'message': err,
                                    'accuracy': None, 'f1': None, 'best_model': None}

    except subprocess.TimeoutExpired:
        with _img_train_lock:
            _img_train_state = {'status': 'error',
                                'message': 'Training timed out (>5 minutes).',
                                'accuracy': None, 'f1': None, 'best_model': None}
    except Exception as e:
        with _img_train_lock:
            _img_train_state = {'status': 'error', 'message': str(e),
                                'accuracy': None, 'f1': None, 'best_model': None}


@app.route('/image/train', methods=['POST'])
def image_train():
    with _img_train_lock:
        if _img_train_state['status'] == 'running':
            return jsonify({'success': False,
                            'message': 'Image model training already in progress.'}), 429

    # make sure the image folders exist and have at least some images
    dep_dir = os.path.join('dataset_images', 'depressed')
    nrm_dir = os.path.join('dataset_images', 'normal')
    if not os.path.isdir(dep_dir) or not os.path.isdir(nrm_dir):
        return jsonify({'success': False,
                        'message': 'dataset_images/depressed/ and dataset_images/normal/ folders are required.'}), 400

    dep_imgs = [f for f in os.listdir(dep_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
    nrm_imgs = [f for f in os.listdir(nrm_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
    if len(dep_imgs) == 0 or len(nrm_imgs) == 0:
        return jsonify({'success': False,
                        'message': f'Need images in both folders. Found {len(dep_imgs)} depressed, {len(nrm_imgs)} normal.'}), 400

    with _img_train_lock:
        _img_train_state['status']  = 'running'
        _img_train_state['message'] = 'Starting image training…'

    t = threading.Thread(target=_run_image_training, daemon=True)
    t.start()
    return jsonify({
        'success': True,
        'message': f'Image training started. Dataset: {len(dep_imgs)} depressed / {len(nrm_imgs)} normal images.',
    }), 200


@app.route('/image/train/status', methods=['GET'])
def image_train_status():
    with _img_train_lock:
        state = dict(_img_train_state)
    state['model_exists'] = os.path.exists(os.path.join('models', 'image_gb_model.pkl'))
    state['dataset_info'] = _get_dataset_info()
    return jsonify(state), 200


def _get_dataset_info():
    """Count images in the dataset_images folders."""
    try:
        dep = len([f for f in os.listdir('dataset_images/depressed')
                   if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
        nrm = len([f for f in os.listdir('dataset_images/normal')
                   if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
        return {'depressed': dep, 'normal': nrm, 'total': dep + nrm}
    except Exception:
        return {'depressed': 0, 'normal': 0, 'total': 0}


# ---
# Prediction endpoint
# Accepts text and/or image, runs the model, saves to history.
# ---

@app.route('/predict', methods=['POST'])
def predict():
    text       = request.form.get('text', '')
    image_path = None

    if 'image' in request.files:
        img_file = request.files['image']
        if img_file.filename != '' and allowed_file(img_file.filename, ALLOWED_EXTENSIONS_IMG):
            filename   = secure_filename(img_file.filename)
            image_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            img_file.save(image_path)

    if not text.strip() and not image_path:
        return jsonify({'success': False, 'message': 'Please provide text or an image.'}), 400

    result, error = predict_depression(text, image_path)
    if error or not isinstance(result, dict):
        return jsonify({'success': False, 'message': str(error)}), 500

    # save to history — if this fails for any reason, don't crash the response
    try:
        save_prediction(
            text=text,
            prediction=result['prediction'],
            confidence=result['confidence'],
            severity=result['severity']['label'],
            emotions=result['emotions'],
            text_score=result.get('text_score'),
            image_score=result.get('image_score'),
            has_image=image_path is not None,
        )
    except Exception:
        pass

    return jsonify({'success': True, **result}), 200


# ---
# History endpoints
# ---

@app.route('/history/data', methods=['GET'])
def history_data():
    try:
        predictions = get_all_predictions(limit=200)
        return jsonify({'success': True, 'predictions': predictions}), 200
    except Exception as e:
        return jsonify({'success': False, 'message': str(e)}), 500


@app.route('/history/delete/<int:pred_id>', methods=['DELETE'])
def delete_pred(pred_id):
    try:
        delete_prediction(pred_id)
        return jsonify({'success': True}), 200
    except Exception as e:
        return jsonify({'success': False, 'message': str(e)}), 500


@app.route('/history/clear', methods=['DELETE'])
def clear_hist():
    try:
        clear_history()
        return jsonify({'success': True, 'message': 'History cleared.'}), 200
    except Exception as e:
        return jsonify({'success': False, 'message': str(e)}), 500


# ---
# Dashboard
# ---

@app.route('/dashboard/data', methods=['GET'])
def dashboard_data():
    try:
        stats = get_dashboard_stats()
        # also attach the latest model comparison info if available
        comp_path = os.path.join('models', 'model_comparison.json')
        if os.path.exists(comp_path):
            with open(comp_path) as f:
                stats['model_info'] = json.load(f)
        return jsonify({'success': True, 'stats': stats}), 200
    except Exception as e:
        return jsonify({'success': False, 'message': str(e)}), 500


# ---
# Batch prediction — upload a CSV and run prediction on every row
# ---

@app.route('/batch/predict', methods=['POST'])
def batch_predict():
    if 'file' not in request.files:
        return jsonify({'success': False, 'message': 'No file provided.'}), 400

    file = request.files['file']
    if not allowed_file(file.filename, ALLOWED_EXTENSIONS_CSV):
        return jsonify({'success': False, 'message': 'Only CSV files are allowed.'}), 400

    try:
        df = pd.read_csv(file)
        col_map  = {c.lower().strip(): c for c in df.columns}
        text_col = (
            col_map.get('text')    or col_map.get('tweet')   or
            col_map.get('post')    or col_map.get('statement') or
            col_map.get('content') or col_map.get('message') or
            col_map.get('review')  or col_map.get('comment')
        )

        if not text_col:
            return jsonify({
                'success': False,
                'message': (f"No text column found. Columns detected: {list(df.columns)}. "
                            f"Please rename your text column to: text, tweet, post, statement, or content.")
            }), 400

        results    = []
        dep_count  = 0

        for _, row in df.iterrows():
            raw_text = str(row[text_col])
            result, err = predict_depression(raw_text, None)
            if result:
                if result['prediction'] == 'Depressed':
                    dep_count += 1
                results.append({
                    'text':       (raw_text[:120] + '…') if len(raw_text) > 120 else raw_text,
                    'prediction': result['prediction'],
                    'confidence': round(result['confidence'] * 100, 1),
                    'severity':   result['severity']['label'],
                    'color':      result['severity']['color'],
                })
                # save each to history as well
                try:
                    save_prediction(
                        text=raw_text,
                        prediction=result['prediction'],
                        confidence=result['confidence'],
                        severity=result['severity']['label'],
                        emotions=result['emotions'],
                        text_score=result.get('text_score'),
                        image_score=None,
                        has_image=False,
                    )
                except Exception:
                    pass
            else:
                results.append({
                    'text':       raw_text[:120],
                    'prediction': 'Error',
                    'confidence': 0,
                    'severity':   'Unknown',
                    'color':      '#6b7280',
                })

        total   = len(results)
        summary = {
            'total':         total,
            'depressed':     dep_count,
            'not_depressed': total - dep_count,
            'depressed_pct': round(dep_count / total * 100, 1) if total else 0,
        }
        return jsonify({'success': True, 'results': results, 'summary': summary}), 200

    except Exception as e:
        return jsonify({'success': False, 'message': f'Error: {str(e)}'}), 500


# ---
# MoodFeed engine
#
# The core idea: instead of just detecting depression, we use the severity
# score to group users and serve them a "reverse feed" — calming content
# for severe cases, uplifting content for moderate, and normal content for happy users.
#
# Groups:
#   0 → Crisis Support (Severe)
#   1 → Mood Boost (High)
#   2 → Uplift Feed (Moderate)
#   3 → Balanced Feed (Low)
#   4 → Positive Continue (Minimal)
#  -1 → Unanalyzed
# ---

MOODFEED_CONFIG = {
    0: {
        'name': 'Crisis Support', 'icon': 'fa-heart-pulse', 'color': '#ef4444',
        'desc': 'Calm, grounding content to stabilise mood and provide immediate support.',
        'feed_mix': [
            {'type': 'Breathing Exercises',   'icon': 'fa-wind',         'pct': 30, 'color': '#06b6d4'},
            {'type': 'Nature & Calm Scenes',  'icon': 'fa-tree',         'pct': 25, 'color': '#22c55e'},
            {'type': 'Crisis Resources',      'icon': 'fa-phone',        'pct': 20, 'color': '#ef4444'},
            {'type': 'Gentle Music',          'icon': 'fa-music',        'pct': 15, 'color': '#a855f7'},
            {'type': 'Positive Affirmations', 'icon': 'fa-star',         'pct': 10, 'color': '#f59e0b'},
        ],
        'suppress': ['Conflict news', 'Body comparison', 'Negativity', 'Horror/Gore'],
        'hotline': 'iCall India: 9152987821',
    },
    1: {
        'name': 'Mood Boost', 'icon': 'fa-sun', 'color': '#f97316',
        'desc': 'Uplifting, feel-good content to gently shift mood toward positivity.',
        'feed_mix': [
            {'type': 'Cute Animals / Pets',  'icon': 'fa-paw',          'pct': 30, 'color': '#f97316'},
            {'type': 'Motivational Quotes',  'icon': 'fa-quote-right',  'pct': 25, 'color': '#6366f1'},
            {'type': 'Comedy & Memes',       'icon': 'fa-face-laugh',   'pct': 20, 'color': '#eab308'},
            {'type': 'Feel-Good Stories',    'icon': 'fa-newspaper',    'pct': 15, 'color': '#22c55e'},
            {'type': 'Nature & Sunsets',     'icon': 'fa-mountain-sun', 'pct': 10, 'color': '#06b6d4'},
        ],
        'suppress': ['Sad news', 'Political arguments', 'Triggering content'],
        'hotline': 'Vandrevala Foundation: 1860-2662-345',
    },
    2: {
        'name': 'Uplift Feed', 'icon': 'fa-arrow-trend-up', 'color': '#eab308',
        'desc': 'A balanced mix of creative, funny and inspiring content.',
        'feed_mix': [
            {'type': 'Travel & Adventure',  'icon': 'fa-plane',      'pct': 25, 'color': '#06b6d4'},
            {'type': 'Comedy & Fun',        'icon': 'fa-face-laugh', 'pct': 25, 'color': '#eab308'},
            {'type': 'Music & Creativity',  'icon': 'fa-music',      'pct': 20, 'color': '#a855f7'},
            {'type': 'Hobbies & DIY',       'icon': 'fa-hammer',     'pct': 15, 'color': '#f97316'},
            {'type': 'Motivational',        'icon': 'fa-fire',       'pct': 15, 'color': '#ef4444'},
        ],
        'suppress': ['Heavy drama', 'Body image content'],
        'hotline': None,
    },
    3: {
        'name': 'Balanced Feed', 'icon': 'fa-scale-balanced', 'color': '#22c55e',
        'desc': 'Mostly regular content with a positive tilt — keep the good vibes going.',
        'feed_mix': [
            {'type': 'General Interest', 'icon': 'fa-globe',     'pct': 40, 'color': '#6366f1'},
            {'type': 'Positive News',    'icon': 'fa-newspaper', 'pct': 25, 'color': '#22c55e'},
            {'type': 'Entertainment',    'icon': 'fa-tv',        'pct': 20, 'color': '#06b6d4'},
            {'type': 'Wellness Tips',    'icon': 'fa-leaf',      'pct': 15, 'color': '#a855f7'},
        ],
        'suppress': [],
        'hotline': None,
    },
    4: {
        'name': 'Positive Continue', 'icon': 'fa-face-smile-beam', 'color': '#6366f1',
        'desc': 'User is doing great — maintain their current positive content stream.',
        'feed_mix': [
            {'type': 'Current Interests',  'icon': 'fa-heart', 'pct': 50, 'color': '#6366f1'},
            {'type': 'Trending & Fun',     'icon': 'fa-fire',  'pct': 30, 'color': '#f97316'},
            {'type': 'Social Connections', 'icon': 'fa-users', 'pct': 20, 'color': '#22c55e'},
        ],
        'suppress': [],
        'hotline': None,
    },
    -1: {
        'name': 'Unanalyzed', 'icon': 'fa-question', 'color': '#6b7280',
        'desc': 'No posts analyzed yet. Submit posts to get a feed recommendation.',
        'feed_mix': [], 'suppress': [], 'hotline': None,
    },
}


@app.route('/feed')
def moodfeed_page():
    return render_template('feed.html')


@app.route('/users')
def users_page():
    return render_template('users.html')


@app.route('/users/add', methods=['POST'])
def users_add():
    data   = request.get_json()
    name   = (data.get('name') or '').strip()
    handle = (data.get('handle') or '').strip()
    if not name:
        return jsonify({'success': False, 'message': 'Name is required.'}), 400
    platform     = data.get('platform', 'Instagram')
    avatar_color = data.get('avatar_color', '#6366f1')
    uid = add_user(name, handle, platform, avatar_color)
    return jsonify({'success': True, 'id': uid})


@app.route('/users/data')
def users_data():
    users = get_all_users()
    # attach the feed config so the frontend knows what group each user is in
    for u in users:
        cfg = MOODFEED_CONFIG.get(u['group_id'], MOODFEED_CONFIG[-1])
        u['feed_name']  = cfg['name']
        u['feed_color'] = cfg['color']
        u['feed_icon']  = cfg['icon']
    return jsonify({'success': True, 'users': users})


@app.route('/users/analyze', methods=['POST'])
def users_analyze():
    """Analyze a post for a specific user and save it to their profile."""
    data    = request.get_json()
    user_id = data.get('user_id')
    text    = (data.get('text') or '').strip()

    if not user_id or not text:
        return jsonify({'success': False, 'message': 'user_id and text required.'}), 400

    try:
        result, _err = predict_depression(text, image_path=None)
        if _err or not isinstance(result, dict):
            return jsonify({'success': False, 'message': str(_err)}), 500

        # severity can be a dict or string depending on code path — handle both
        severity_label = (result['severity']['label']
                          if isinstance(result.get('severity'), dict)
                          else str(result.get('severity', 'Unknown')))

        save_user_post(
            user_id=user_id,
            text=text,
            prediction=result['prediction'],
            confidence=result['confidence'],
            severity=severity_label,
            emotions=result.get('emotions', {}),
        )

        # recompute this user's group after adding the new post
        posts   = get_user_posts(user_id)
        from database import _compute_group
        sev_csv = ','.join(p['severity'] for p in posts)
        sev_label, group_id, group_name = _compute_group(sev_csv, len(posts))
        cfg = MOODFEED_CONFIG.get(group_id, MOODFEED_CONFIG[-1])

        # the severity field in result is a dict — serialize it to a string for the response
        clean_result          = dict(result)
        clean_result['severity'] = severity_label

        return jsonify({
            'success':    True,
            'result':     clean_result,
            'group_id':   group_id,
            'group_name': group_name,
            'feed_name':  cfg['name'],
            'feed_color': cfg['color'],
            'feed_icon':  cfg['icon'],
        })

    except Exception as e:
        return jsonify({'success': False, 'message': str(e)}), 500


@app.route('/users/posts/<int:user_id>')
def users_posts(user_id):
    posts = get_user_posts(user_id)
    users = get_all_users()
    user  = next((u for u in users if u['id'] == user_id), None)
    if not user:
        return jsonify({'success': False, 'message': 'User not found'}), 404
    cfg = MOODFEED_CONFIG.get(user['group_id'], MOODFEED_CONFIG[-1])
    return jsonify({'success': True, 'posts': posts, 'user': user, 'feed_config': cfg})


@app.route('/users/delete/<int:user_id>', methods=['DELETE'])
def users_delete(user_id):
    delete_user(user_id)
    return jsonify({'success': True})


@app.route('/feed/data')
def feed_data():
    """Return grouped user data + feed config for the MoodFeed dashboard."""
    groups    = get_group_stats()
    all_users = get_all_users()
    group_list = []
    for gid in [0, 1, 2, 3, 4, -1]:
        cfg   = MOODFEED_CONFIG[gid]
        users = groups.get(gid, [])
        group_list.append({
            'group_id':   gid,
            'name':       cfg['name'],
            'icon':       cfg['icon'],
            'color':      cfg['color'],
            'desc':       cfg['desc'],
            'feed_mix':   cfg['feed_mix'],
            'suppress':   cfg['suppress'],
            'hotline':    cfg['hotline'],
            'user_count': len(users),
            'users':      users,
        })
    return jsonify({'success': True, 'groups': group_list, 'total_users': len(all_users)})


# ---
# Evaluation page — shows detailed confusion matrix and model comparison
# ---

@app.route('/evaluation')
def evaluation_page():
    return render_template('evaluation.html')


@app.route('/evaluation/data')
def evaluation_data():
    result = {'text': None, 'image': None}

    comp_path = os.path.join('models', 'model_comparison.json')
    if os.path.exists(comp_path):
        with open(comp_path) as f:
            result['text'] = json.load(f)

    meta_path = os.path.join('models', 'image_model_meta.json')
    if os.path.exists(meta_path):
        with open(meta_path) as f:
            result['image'] = json.load(f)

    return jsonify({'success': True, **result})


# ---
# Feed simulator — shows a phone mockup with sample posts for a given group
# ---

@app.route('/feed/simulate')
def feed_simulate_page():
    return render_template('feed_simulate.html')


@app.route('/feed/simulate/cards')
def feed_simulate_cards():
    """Return curated sample posts for the simulator based on group ID."""
    group_id = int(request.args.get('group', 1))

    # hand-picked sample posts for each group
    # in production these would come from a real recommendation engine
    SAMPLE_POSTS = {
        0: [  # crisis group — calming/grounding content
            {'type': 'breathing', 'icon': 'fa-wind', 'color': '#06b6d4',
             'label': 'Breathing Exercise', 'tag': 'Wellness',
             'content': '🌬️ Box Breathing: Inhale 4s → Hold 4s → Exhale 4s → Hold 4s. Repeat 4 times. Your nervous system will thank you.',
             'img': 'https://images.unsplash.com/photo-1506126613408-eca07ce68773?w=400&q=80'},
            {'type': 'nature', 'icon': 'fa-tree', 'color': '#22c55e',
             'label': 'Calm Scene', 'tag': 'Nature',
             'content': '🌊 Let the ocean wash your worries away. You are stronger than the storm.',
             'img': 'https://images.unsplash.com/photo-1505118380757-91f5f5632de0?w=400&q=80'},
            {'type': 'affirmation', 'icon': 'fa-star', 'color': '#f59e0b',
             'label': 'Affirmation', 'tag': 'Mental Health',
             'content': '💛 "You don\'t have to have it all figured out to move forward. One breath. One step. That\'s enough."'},
            {'type': 'resource', 'icon': 'fa-phone', 'color': '#ef4444',
             'label': 'Support Resource', 'tag': 'Crisis Help',
             'content': '📞 You are not alone. iCall India: 9152987821 | Vandrevala Foundation: 1860-2662-345 | Available 24/7.'},
            {'type': 'music', 'icon': 'fa-music', 'color': '#a855f7',
             'label': 'Calming Music', 'tag': 'Audio',
             'content': '🎵 "Weightless" by Marconi Union — scientifically proven to reduce anxiety by 65%. Put on headphones and just breathe.',
             'img': 'https://images.unsplash.com/photo-1511671782779-c97d3d27a1d4?w=400&q=80'},
        ],
        1: [  # high risk — mood boost content
            {'type': 'animal', 'icon': 'fa-paw', 'color': '#f97316',
             'label': 'Cute Animals', 'tag': 'Feel Good',
             'content': '🐶 Golden retriever puppy sees snow for the first time. This 14-second video will fix your entire day.',
             'img': 'https://images.unsplash.com/photo-1587300003388-59208cc962cb?w=400&q=80'},
            {'type': 'quote', 'icon': 'fa-quote-right', 'color': '#6366f1',
             'label': 'Motivational', 'tag': 'Inspiration',
             'content': '✨ "Even the darkest night will end and the sun will rise." — Victor Hugo\n\nYou\'ve survived 100% of your bad days so far.'},
            {'type': 'comedy', 'icon': 'fa-face-laugh', 'color': '#eab308',
             'label': 'Comedy', 'tag': 'Humor',
             'content': '😂 When you finally clean your room and feel like a completely different person with their life together.',
             'img': 'https://images.unsplash.com/photo-1524253482453-3fed8d2fe12b?w=400&q=80'},
            {'type': 'story', 'icon': 'fa-newspaper', 'color': '#22c55e',
             'label': 'Feel-Good Story', 'tag': 'Positive News',
             'content': '🌟 A 92-year-old published her first novel after 40 years of rejection letters. Hit the bestseller list in 3 weeks. It\'s never too late.'},
            {'type': 'nature', 'icon': 'fa-mountain-sun', 'color': '#06b6d4',
             'label': 'Sunrise', 'tag': 'Nature',
             'content': '🌅 Every sunrise is proof that there\'s always a new beginning waiting for you.',
             'img': 'https://images.unsplash.com/photo-1500534314209-a25ddb2bd429?w=400&q=80'},
        ],
        2: [  # moderate — uplift feed
            {'type': 'travel', 'icon': 'fa-plane', 'color': '#06b6d4',
             'label': 'Travel', 'tag': 'Adventure',
             'content': '✈️ The Maldives on a budget: 7 hidden islands you can actually afford. Link in bio.',
             'img': 'https://images.unsplash.com/photo-1514282401047-d79a71a590e8?w=400&q=80'},
            {'type': 'comedy', 'icon': 'fa-face-laugh', 'color': '#eab308',
             'label': 'Trending Meme', 'tag': 'Humor',
             'content': '😄 POV: You said "I\'ll just check one notification" and it\'s now 3am and you know everything about a stranger\'s wedding from 2019.'},
            {'type': 'music', 'icon': 'fa-music', 'color': '#a855f7',
             'label': 'Music Discovery', 'tag': 'Music',
             'content': '🎸 This underground indie track has 300 plays and deserves 300 million. Your new favorite song nobody knows yet.',
             'img': 'https://images.unsplash.com/photo-1493225457124-a3eb161ffa5f?w=400&q=80'},
            {'type': 'hobby', 'icon': 'fa-hammer', 'color': '#f97316',
             'label': 'DIY Project', 'tag': 'Creative',
             'content': '🪴 Turned a broken pallet and ₹200 of seeds into this balcony garden in 3 weeks. Step-by-step in the comments!',
             'img': 'https://images.unsplash.com/photo-1416879595882-3373a0480b5b?w=400&q=80'},
            {'type': 'motivational', 'icon': 'fa-fire', 'color': '#ef4444',
             'label': 'Motivational', 'tag': 'Growth',
             'content': '🔥 Your comfort zone is comfortable because nothing grows there. One scary action per day. That\'s all.'},
        ],
        3: [  # low risk — balanced
            {'type': 'news', 'icon': 'fa-newspaper', 'color': '#22c55e',
             'label': 'Positive News', 'tag': 'Good News',
             'content': '🌍 Scientists restored 30,000 acres of coral reef off Australia. Coverage up 28% in 3 years.',
             'img': 'https://images.unsplash.com/photo-1518020382113-a7e8fc38eac9?w=400&q=80'},
            {'type': 'general', 'icon': 'fa-globe', 'color': '#6366f1',
             'label': 'Trending', 'tag': 'Technology',
             'content': '💻 Indian startup built an AI that translates sign language to text in real-time with 96% accuracy. Built by a deaf engineer.'},
            {'type': 'wellness', 'icon': 'fa-leaf', 'color': '#a855f7',
             'label': 'Wellness Tip', 'tag': 'Health',
             'content': '🥗 5-minute morning routine that actually sticks: water → 10 pushups → one thing you\'re grateful for. That\'s it.',
             'img': 'https://images.unsplash.com/photo-1490645935967-10de6ba17061?w=400&q=80'},
            {'type': 'entertainment', 'icon': 'fa-tv', 'color': '#06b6d4',
             'label': 'Entertainment', 'tag': 'Cinema',
             'content': '🎬 10 movies that permanently changed the way people see the world. How many have you watched?'},
        ],
        4: [  # happy — continue positive
            {'type': 'interest', 'icon': 'fa-heart', 'color': '#6366f1',
             'label': 'Your Interests', 'tag': 'For You',
             'content': '🎯 The secret to building habits that actually stick — the 2-minute rule explained.',
             'img': 'https://images.unsplash.com/photo-1552664730-d307ca884978?w=400&q=80'},
            {'type': 'trending', 'icon': 'fa-fire', 'color': '#f97316',
             'label': 'Trending Now', 'tag': 'Viral',
             'content': '🔥 This 22-year-old taught himself 4 programming languages in 8 months, landed a ₹40L package, and documented everything.'},
            {'type': 'social', 'icon': 'fa-users', 'color': '#22c55e',
             'label': 'Friends Activity', 'tag': 'Social',
             'content': '👋 3 of your connections joined a new hiking group. Weekend trails, good vibes. Join them?',
             'img': 'https://images.unsplash.com/photo-1551632811-561732d1e306?w=400&q=80'},
            {'type': 'interest', 'icon': 'fa-heart', 'color': '#6366f1',
             'label': 'Recommended', 'tag': 'For You',
             'content': '⭐ People who liked what you liked also loved this: 12-min documentary on how Japan\'s bullet trains are never late.'},
        ],
    }

    posts = SAMPLE_POSTS.get(group_id, SAMPLE_POSTS[1])
    cfg   = MOODFEED_CONFIG.get(group_id, MOODFEED_CONFIG[1])
    return jsonify({'success': True, 'posts': posts,
                    'group_name': cfg['name'], 'group_color': cfg['color'],
                    'group_icon': cfg['icon']})


if __name__ == '__main__':
    app.run(host='127.0.0.1', port=5000, debug=False)

