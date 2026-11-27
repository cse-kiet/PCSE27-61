# database.py
# SQLite layer for storing predictions, user profiles and their posts.
# We use SQLite because it's lightweight and doesn't need a separate server — 
# all data goes into mindscan.db in the project root.

import sqlite3
import ast
from datetime import datetime

DB_PATH = 'mindscan.db'


def init_db():
    """Set up the database tables on first run. Safe to call multiple times."""
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()

    # main predictions table — stores every analysis the user runs
    c.execute('''
        CREATE TABLE IF NOT EXISTS predictions (
            id           INTEGER PRIMARY KEY AUTOINCREMENT,
            text_snippet TEXT,
            full_text    TEXT,
            prediction   TEXT,
            confidence   REAL,
            severity     TEXT,
            emotions     TEXT,
            text_score   REAL,
            image_score  REAL,
            has_image    INTEGER DEFAULT 0,
            timestamp    TEXT
        )
    ''')

    # user profiles for the MoodFeed engine
    c.execute('''
        CREATE TABLE IF NOT EXISTS users (
            id           INTEGER PRIMARY KEY AUTOINCREMENT,
            name         TEXT NOT NULL,
            handle       TEXT,
            platform     TEXT DEFAULT 'Instagram',
            avatar_color TEXT DEFAULT '#6366f1',
            created_at   TEXT
        )
    ''')

    # posts associated with each user (for group-level analysis)
    c.execute('''
        CREATE TABLE IF NOT EXISTS user_posts (
            id             INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id        INTEGER NOT NULL,
            text           TEXT,
            prediction     TEXT,
            confidence     REAL,
            severity       TEXT,
            severity_score REAL,
            emotions       TEXT,
            timestamp      TEXT,
            FOREIGN KEY(user_id) REFERENCES users(id)
        )
    ''')

    conn.commit()
    conn.close()


def save_prediction(text, prediction, confidence, severity, emotions,
                    text_score=None, image_score=None, has_image=False):
    """Save a prediction result to history."""
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()

    # store a short preview of the text for display in history
    snippet = (text[:97] + '...') if len(text) > 100 else text

    c.execute('''
        INSERT INTO predictions
            (text_snippet, full_text, prediction, confidence, severity,
             emotions, text_score, image_score, has_image, timestamp)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    ''', (
        snippet,
        text,
        prediction,
        round(float(confidence), 4),
        severity,
        str(emotions),
        round(float(text_score), 4) if text_score is not None else None,
        round(float(image_score), 4) if image_score is not None else None,
        1 if has_image else 0,
        datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
    ))

    pred_id = c.lastrowid
    conn.commit()
    conn.close()
    return pred_id


def get_all_predictions(limit=200):
    """Fetch recent predictions for the history page."""
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute('''
        SELECT id, text_snippet, prediction, confidence, severity,
               emotions, has_image, timestamp
        FROM predictions ORDER BY id DESC LIMIT ?
    ''', (limit,))
    rows = c.fetchall()
    conn.close()

    cols = ['id', 'text_snippet', 'prediction', 'confidence',
            'severity', 'emotions', 'has_image', 'timestamp']
    result = []
    for row in rows:
        d = dict(zip(cols, row))
        try:
            d['emotions'] = ast.literal_eval(d['emotions']) if d['emotions'] else {}
        except Exception:
            d['emotions'] = {}
        result.append(d)
    return result


def get_dashboard_stats():
    """Pull aggregated numbers for the dashboard — totals, trends, severity splits."""
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()

    c.execute('SELECT COUNT(*) FROM predictions')
    total = c.fetchone()[0]

    c.execute("SELECT COUNT(*) FROM predictions WHERE prediction = 'Depressed'")
    dep_count = c.fetchone()[0]

    c.execute('SELECT AVG(confidence) FROM predictions')
    avg_conf = c.fetchone()[0] or 0.0

    # how many of each severity level we've seen
    c.execute('SELECT severity, COUNT(*) FROM predictions GROUP BY severity')
    severity_dist = {row[0]: row[1] for row in c.fetchall()}

    # daily trend for the last 30 days
    c.execute('''
        SELECT
            substr(timestamp, 1, 10) AS day,
            COUNT(*) AS total,
            SUM(CASE WHEN prediction = 'Depressed' THEN 1 ELSE 0 END) AS depressed
        FROM predictions
        WHERE timestamp >= date('now', '-30 days')
        GROUP BY day
        ORDER BY day
    ''')
    trend = [{'date': r[0], 'total': r[1], 'depressed': r[2]} for r in c.fetchall()]

    conn.close()

    return {
        'total':          total,
        'depressed':      dep_count,
        'not_depressed':  total - dep_count,
        'depressed_pct':  round((dep_count / total * 100), 1) if total else 0,
        'avg_confidence': round(avg_conf * 100, 1),
        'severity_dist':  severity_dist,
        'trend':          trend,
    }


def delete_prediction(pred_id):
    """Remove a single record from history."""
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute('DELETE FROM predictions WHERE id = ?', (pred_id,))
    conn.commit()
    conn.close()


def clear_history():
    """Delete all prediction records."""
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute('DELETE FROM predictions')
    conn.commit()
    conn.close()


# ---
# MoodFeed user management
# Each user can have multiple posts analyzed. We average their severity
# scores to assign them to one of 5 feed groups.
# ---

# numeric score for each severity label — used to compute group averages
SEVERITY_SCORE = {
    'Severe Risk':   1.0,
    'High Risk':     0.75,
    'Moderate Risk': 0.5,
    'Low Risk':      0.25,
    'Minimal Risk':  0.0,
}


def add_user(name, handle, platform='Instagram', avatar_color='#6366f1'):
    """Add a new social media user profile."""
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute(
        'INSERT INTO users (name, handle, platform, avatar_color, created_at) VALUES (?, ?, ?, ?, ?)',
        (name.strip(), handle.strip(), platform, avatar_color,
         datetime.now().strftime('%Y-%m-%d %H:%M:%S'))
    )
    uid = c.lastrowid
    conn.commit()
    conn.close()
    return uid


def get_all_users():
    """Return all users with their aggregate stats and MoodFeed group assignment."""
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute('''
        SELECT u.id, u.name, u.handle, u.platform, u.avatar_color, u.created_at,
               COUNT(p.id)              AS post_count,
               AVG(p.confidence)        AS avg_confidence,
               MAX(p.timestamp)         AS last_active,
               GROUP_CONCAT(p.severity) AS severities
        FROM users u
        LEFT JOIN user_posts p ON p.user_id = u.id
        GROUP BY u.id
        ORDER BY u.id DESC
    ''')
    rows = c.fetchall()
    conn.close()

    result = []
    for r in rows:
        uid, name, handle, platform, color, created, cnt, avg_conf, last, sevs = r

        # figure out which MoodFeed group this user belongs to
        sev_label, group_id, group_name = _compute_group(sevs, cnt)

        result.append({
            'id':             uid,
            'name':           name,
            'handle':         handle or '',
            'platform':       platform,
            'avatar_color':   color,
            'created_at':     created,
            'post_count':     cnt or 0,
            'avg_confidence': round((avg_conf or 0) * 100, 1),
            'last_active':    last or '—',
            'severity_label': sev_label,
            'group_id':       group_id,
            'group_name':     group_name,
        })
    return result


def _compute_group(severities_csv, post_count):
    """
    Given a comma-separated string of severity labels from a user's posts,
    compute their average severity score and map it to a MoodFeed group.
    Returns (severity_label, group_id, group_name).
    """
    if not severities_csv or not post_count:
        return 'Unknown', -1, 'Unanalyzed'

    labels = severities_csv.split(',')
    scores = [SEVERITY_SCORE.get(s.strip(), 0.5) for s in labels]
    avg    = sum(scores) / len(scores) if scores else 0.5

    if avg >= 0.85:  return 'Severe Risk',   0, 'Crisis Support'
    if avg >= 0.60:  return 'High Risk',     1, 'Mood Boost'
    if avg >= 0.35:  return 'Moderate Risk', 2, 'Uplift Feed'
    if avg >= 0.15:  return 'Low Risk',      3, 'Balanced Feed'
    return               'Minimal Risk',     4, 'Positive Continue'


def save_user_post(user_id, text, prediction, confidence, severity, emotions):
    """Save a post analysis result for a specific user."""
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    sev_score = SEVERITY_SCORE.get(severity, 0.5)
    c.execute(
        '''INSERT INTO user_posts
           (user_id, text, prediction, confidence, severity, severity_score, emotions, timestamp)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?)''',
        (user_id, text, prediction, confidence, severity, sev_score,
         str(emotions), datetime.now().strftime('%Y-%m-%d %H:%M:%S'))
    )
    conn.commit()
    conn.close()


def get_user_posts(user_id):
    """Get all posts for a specific user."""
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute(
        'SELECT id, text, prediction, confidence, severity, emotions, timestamp '
        'FROM user_posts WHERE user_id=? ORDER BY id DESC',
        (user_id,)
    )
    rows = c.fetchall()
    conn.close()

    cols = ['id', 'text', 'prediction', 'confidence', 'severity', 'emotions', 'timestamp']
    result = []
    for r in rows:
        d = dict(zip(cols, r))
        try:
            d['emotions'] = ast.literal_eval(d['emotions']) if d['emotions'] else {}
        except Exception:
            d['emotions'] = {}
        result.append(d)
    return result


def get_group_stats():
    """Group all users by their MoodFeed group ID."""
    users = get_all_users()
    groups = {0: [], 1: [], 2: [], 3: [], 4: [], -1: []}
    for u in users:
        groups[u['group_id']].append(u)
    return groups


def delete_user(user_id):
    """Remove a user and all their posts."""
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute('DELETE FROM user_posts WHERE user_id=?', (user_id,))
    c.execute('DELETE FROM users WHERE id=?', (user_id,))
    conn.commit()
    conn.close()
