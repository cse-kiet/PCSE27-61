# model.py
# This is the core ML file — handles training and prediction for the depression detection system.
# We train 4 different classifiers and pick the best one based on F1 score.
# We also do a heuristic check on the raw text before using the ML score,
# because the ML model alone sometimes misses obvious crisis phrases.

import os
import re
import json
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import SGDClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import joblib
import numpy as np

from utils import preprocess_text, process_image

# paths for saving trained models
MODEL_DIR       = 'models'
os.makedirs(MODEL_DIR, exist_ok=True)
MODEL_PATH      = os.path.join(MODEL_DIR, 'model.pkl')
VECTORIZER_PATH = os.path.join(MODEL_DIR, 'vectorizer.pkl')
COMPARISON_PATH = os.path.join(MODEL_DIR, 'model_comparison.json')


# keywords for detecting different emotions in text
# grouped by emotion type — these are matched against the raw post
EMOTION_KEYWORDS = {
    'Sadness':      ['sad', 'cry', 'tears', 'grief', 'miserable', 'heartbreak',
                     'broken', 'shattered', 'sorrow', 'weep', 'desolate', 'crying'],
    'Anxiety':      ['anxious', 'anxiety', 'overthinking', 'overwhelmed', 'worry',
                     'scared', 'fear', 'panic', 'nervous', 'stress', 'stressed', 'dread'],
    'Hopelessness': ['hopeless', 'pointless', 'worthless', 'useless', 'give up',
                     'no point', 'meaningless', 'helpless', 'futile', 'defeated', 'lost'],
    'Loneliness':   ['alone', 'lonely', 'isolated', 'nobody', 'no one', 'forgotten',
                     'invisible', 'abandoned', 'disconnected', 'unwanted'],
    'Anger':        ['hate', 'angry', 'frustrated', 'rage', 'furious', 'mad',
                     'bitter', 'resentment', 'irritated', 'hostile'],
    'Numbness':     ['numb', 'empty', 'hollow', 'void', 'blank', 'detached',
                     'nothing', 'indifferent', 'apathetic', 'zombie'],
}


def get_severity_level(score):
    """
    Takes a depression score (0 to 1) and maps it to a 5-tier label.
    Returns a dict with label, color, icon, and a short advice string.
    Thresholds were decided based on the distribution of scores in testing.
    """
    if score < 0.20:
        return {
            'label': 'Minimal Risk',
            'color': '#10b981',
            'badge': 'success',
            'icon': '🟢',
            'advice': 'No significant indicators detected. Keep maintaining healthy habits and self-care routines.',
        }
    elif score < 0.40:
        return {
            'label': 'Low Risk',
            'color': '#f59e0b',
            'badge': 'warning',
            'icon': '🟡',
            'advice': 'Mild indicators present. Practise self-care, connect with friends, and monitor your well-being.',
        }
    elif score < 0.60:
        return {
            'label': 'Moderate Risk',
            'color': '#f97316',
            'badge': 'orange',
            'icon': '🟠',
            'advice': 'Moderate signs of distress detected. Consider speaking with a trusted person, counsellor, or therapist.',
        }
    elif score < 0.80:
        return {
            'label': 'High Risk',
            'color': '#ef4444',
            'badge': 'danger',
            'icon': '🔴',
            'advice': 'Strong indicators of depression present. Professional mental health consultation is strongly recommended.',
        }
    else:
        return {
            'label': 'Severe Risk',
            'color': '#9f1239',
            'badge': 'dark',
            'icon': '⛔',
            'advice': 'Very high distress signals detected. Please reach out to a mental health professional immediately.',
        }


def get_emotion_breakdown(text):
    """
    Counts keyword matches for each emotion category and normalises them
    to a 0-100 scale relative to the most-present emotion.
    Returns a dict like {'Sadness': 80, 'Anxiety': 40, ...}
    """
    if not text:
        return {e: 0 for e in EMOTION_KEYWORDS}

    t = text.lower()
    raw = {e: sum(1 for kw in kws if kw in t) for e, kws in EMOTION_KEYWORDS.items()}
    peak = max(raw.values()) if raw else 0

    # nothing matched at all
    if peak == 0:
        return {e: 0 for e in EMOTION_KEYWORDS}

    return {e: min(100, int((v / peak) * 100)) for e, v in raw.items()}


def _evaluate(clf, X_test, y_test):
    """
    Helper that evaluates a trained classifier on the test set.
    Returns accuracy, precision, recall, f1, and the raw confusion matrix numbers.
    """
    from sklearn.metrics import confusion_matrix as sk_cm
    y_pred = clf.predict(X_test)
    cm = sk_cm(y_test, y_pred, labels=[0, 1])
    tn, fp, fn, tp = int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1])

    return {
        'accuracy':  round(float(accuracy_score(y_test, y_pred)), 4),
        'precision': round(float(precision_score(y_test, y_pred, pos_label=1, zero_division=0)), 4),
        'recall':    round(float(recall_score(y_test, y_pred, pos_label=1, zero_division=0)), 4),
        'f1':        round(float(f1_score(y_test, y_pred, pos_label=1, zero_division=0)), 4),
        'confusion': {'tp': tp, 'fp': fp, 'tn': tn, 'fn': fn},
    }


def train_model(dataset_path):
    """
    Main training function. Loads a CSV, preprocesses text, trains 4 models,
    picks the best by F1 score, saves it, and returns the comparison results.

    Returns a tuple: (success: bool, message: str, comparison_data: dict or None)
    """
    try:
        df = pd.read_csv(dataset_path)

        # try to figure out which column is text and which is the label
        # datasets from different sources use different column names
        col_map = {c.lower().strip(): c for c in df.columns}
        text_col = (
            col_map.get('text')      or col_map.get('clean_text') or
            col_map.get('content')   or col_map.get('tweet')      or
            col_map.get('post')      or col_map.get('message')    or
            col_map.get('statement') or col_map.get('body')       or
            col_map.get('description') or col_map.get('sentence') or
            col_map.get('review')    or col_map.get('comment')    or
            col_map.get('posts')     or col_map.get('texts')      or
            col_map.get('data')      or col_map.get('input')
        )
        label_col = (
            col_map.get('label')      or col_map.get('is_depression') or
            col_map.get('target')     or col_map.get('class')         or
            col_map.get('depressed')  or col_map.get('depression')    or
            col_map.get('sentiment')  or col_map.get('category')      or
            col_map.get('status')     or col_map.get('output')        or
            col_map.get('diagnosis')  or col_map.get('condition')     or
            col_map.get('type')       or col_map.get('labels')
        )

        if not text_col or not label_col:
            return False, (
                f"CSV not compatible. Found columns: {list(df.columns)}. "
                f"Needs a text column (e.g. text/tweet/post/statement) and a "
                f"label column (e.g. label/target/is_depression)."
            ), None

        df = df[[text_col, label_col]].dropna()
        df.columns = ['text', 'label']

        # normalise labels — datasets use all kinds of strings for 0/1
        df['label'] = df['label'].astype(str).str.lower().str.strip()
        label_map = {
            'depressed': 1, 'depression': 1, 'yes': 1, 'true': 1,  '1': 1,
            'not depressed': 0, 'normal': 0, 'no': 0, 'false': 0,  '0': 0,
            'positive': 1, 'negative': 0,
            # some datasets include other mental health categories — treat as depressed
            'anxiety': 1, 'suicidal': 1, 'stress': 1, 'bipolar': 1,
            'personality disorder': 1,
        }
        df['label']      = df['label'].map(label_map)
        df['label']      = pd.to_numeric(df['label'], errors='coerce')
        df               = df.dropna(subset=['label'])
        df['label']      = df['label'].astype(int)
        df['clean_text'] = df['text'].apply(preprocess_text)
        df               = df[df['clean_text'].str.len() > 0]

        if df.empty:
            return False, "Dataset is empty after preprocessing.", None

        # cap at 40k rows to avoid very long training times
        MAX_ROWS = 40_000
        if len(df) > MAX_ROWS:
            df = df.sample(n=MAX_ROWS, random_state=42)

        n_dep     = int((df['label'] == 1).sum())
        n_not_dep = int((df['label'] == 0).sum())
        total     = len(df)

        X_train, X_test, y_train, y_test = train_test_split(
            df['clean_text'], df['label'],
            test_size=0.2, random_state=42, stratify=df['label']
        )

        # TF-IDF with bigrams — gives better context than single words
        vectorizer = TfidfVectorizer(
            max_features=10_000, ngram_range=(1, 2), sublinear_tf=True, min_df=2
        )
        X_train_vec = vectorizer.fit_transform(X_train)
        X_test_vec  = vectorizer.transform(X_test)

        # all 4 candidates — we train each and compare
        candidates = {
            'Logistic Regression': LogisticRegression(
                random_state=42, class_weight='balanced',
                C=1.0, max_iter=300, solver='saga', n_jobs=-1
            ),
            'Naive Bayes': CalibratedClassifierCV(
                MultinomialNB(alpha=0.1), cv=2
            ),
            'Linear SVM': CalibratedClassifierCV(
                LinearSVC(random_state=42, class_weight='balanced', max_iter=1000), cv=2
            ),
            'SGD Classifier': SGDClassifier(
                loss='modified_huber', random_state=42,
                class_weight='balanced', n_jobs=-1, max_iter=100
            ),
        }

        comparison   = {}
        best_model   = None
        best_f1      = -1.0
        best_name    = ''
        best_metrics = {}

        for name, clf in candidates.items():
            try:
                clf.fit(X_train_vec, y_train)
                metrics = _evaluate(clf, X_test_vec, y_test)
                comparison[name] = metrics
                if metrics['f1'] > best_f1:
                    best_f1      = metrics['f1']
                    best_model   = clf
                    best_name    = name
                    best_metrics = metrics
            except Exception as ex:
                # if one model fails, log it and continue with the rest
                comparison[name] = {
                    'error': str(ex), 'accuracy': 0,
                    'precision': 0, 'recall': 0, 'f1': 0
                }

        # save the best model and vectorizer to disk
        joblib.dump(best_model, MODEL_PATH)
        joblib.dump(vectorizer, VECTORIZER_PATH)

        comparison_data = {
            'comparison': comparison,
            'best_model': best_name,
            'dataset': {'total': total, 'depressed': n_dep, 'normal': n_not_dep},
        }
        with open(COMPARISON_PATH, 'w') as f:
            json.dump(comparison_data, f, indent=2)

        msg = (
            f"Training complete! Best model: {best_name}. "
            f"Dataset: {total} samples ({n_dep} depressed / {n_not_dep} normal). "
            f"Accuracy: {best_metrics['accuracy']:.1%} | "
            f"Precision: {best_metrics['precision']:.1%} | "
            f"Recall: {best_metrics['recall']:.1%} | "
            f"F1: {best_metrics['f1']:.1%}"
        )
        return True, msg, comparison_data

    except Exception as e:
        return False, f"Error during training: {str(e)}", None


# ---
# Heuristic scoring engine
#
# We can't just rely on the ML model for everything. If someone writes
# "I want to kill myself", the ML model might not always catch it depending
# on the training data. So we run a keyword/phrase check first and only
# fall back to ML if the heuristic returns -1 (meaning "no clear signal").
#
# This also handles negation — "I'm not sad" should not score high.
# ---

def _heuristic_score(raw_text):
    """
    Checks the raw post text against lists of depressive and positive phrases.
    Returns a float 0.0-1.0, or -1.0 if no clear signal was found
    (in which case the caller should rely on the ML model score).
    """
    t = raw_text.lower().strip()
    # normalise curly quotes to straight — social media posts often have these
    t = t.replace('\u2019', "'").replace('\u2018', "'").replace('`', "'")

    # check for crisis/suicidal phrases first — these always return severe score
    crisis_phrases = [
        # suicidal ideation
        'suicidal', 'feeling suicidal', 'i am suicidal', 'i feel suicidal',
        'i am feeling suicidal', 'becoming suicidal', 'having suicidal thoughts',
        'suicidal thoughts', 'suicidal ideation', 'suicidal feelings',
        'suicidal tendencies', 'suicidal urges',
        # self harm / kill self
        'kill myself', 'kill my self', 'want to kill myself',
        'going to kill myself', 'planning to kill myself',
        'hurt myself', 'hurting myself', 'harm myself', 'harming myself',
        'cut myself', 'cutting myself', 'self harm', 'self-harm',
        # wanting to end life
        'end my life', 'end it all', 'ending my life', 'end my existence',
        'take my own life', 'taking my own life',
        'want to die', 'wanna die', 'i want to die', 'i wanna die',
        'i wish i was dead', 'i wish i were dead', 'wish i was dead',
        'wish i were dead', 'rather be dead', 'better off dead',
        'better off without me', 'world would be better without me',
        'no reason to live', 'no reason to be alive', 'no will to live',
        'nothing to live for', 'cant go on', "can't go on",
        'dont want to be here anymore', "don't want to be here anymore",
        'dont want to exist', "don't want to exist",
        'want to stop existing', 'stop existing', 'cease to exist',
        'thinking about suicide', 'thought about suicide', 'thoughts of suicide',
        'thoughts of ending', 'thinking of ending it', 'thinking about ending it',
        'planning suicide', 'planned suicide',
        # methods/overdose
        'overdose', 'took too many pills', 'took all the pills',
        # goodbye notes
        'writing a goodbye', 'wrote a goodbye', 'suicide note',
        'last time anyone sees me',
    ]
    for phrase in crisis_phrases:
        if phrase in t:
            return 0.97

    # strong depressive language — not as severe as crisis but still very high signal
    hard_depressive = [
        # sleep issues and racing thoughts
        "can't sleep", "cant sleep", "late night thoughts", "can't stop thinking",
        "cant stop thinking", "doesn't stop thinking", "wont stop thinking",
        "brain doesn't stop", "brain wont stop", "brain won't stop",
        "my brain won't shut up", "my brain wont shut up",
        "mind won't stop", "mind wont stop", "mind doesn't stop",
        "3am thoughts", "4am thoughts", "2am thoughts", "up all night",
        # emotional numbness / just existing
        "just existing not living", "just existing", "existing not living",
        "going through the motions", "feel nothing", "feels like nothing",
        "numb to everything", "empty inside", "hollow inside",
        "feel empty", "feeling empty", "felt empty",
        # pain without clear reason (hard to fake these)
        "it hurts but", "it hurts and", "it hurts so much",
        "can't even explain why", "cant even explain why",
        "don't even know why i feel", "dont even know why i feel",
        "hurts but i don't know why", "hurts but i dont know why",
        "i don't know why i'm sad", "i dont know why im sad",
        "sad for no reason", "depressed for no reason",
        "crying for no reason", "cry for no reason",
        "crying without knowing why", "tears for no reason",
        # exhaustion
        "so exhausting", "it's exhausting", "its exhausting",
        "so mentally exhausted", "brain is exhausted",
        "emotionally exhausted", "mentally drained", "emotionally drained",
        # masking / "I'm fine" denial
        "deep down i'm not okay", "deep down im not okay",
        "actually not okay", "i'm not okay", "im not okay",
        "i am not okay", "i am not fine", "i am not alright",
        "lol but deep down", "keep joking but",
        "pretending to be fine", "pretending to be okay",
        "pretending everything is fine", "just another day pretending",
        "pretend fine", "pretend to be fine", "pretend to be okay",
        "i pretend", "i pretend fine", "i pretend to be",
        "smiling but inside", "laughing but inside", "smile but inside",
        "actually i am not", "actually i'm not", "actually im not",
        "but actually not", "but i am not", "but i'm not okay",
        "not really fine", "not really okay", "not really alright",
        "far from okay", "far from fine", "far from alright",
        "nowhere near okay", "nowhere near fine",
        # hopelessness about getting better
        "when does it get better", "will it ever get better",
        "when will it stop", "when will things get better",
        "everyone says it'll get better", "everyone says it gets better",
        "supposed to get better", "told me it gets better",
        "how much longer can i", "i can't do this anymore", "i cant do this anymore",
        # done / isolation
        "done with everything", "so done with life",
        "pushing people away", "no one gets it", "no one understands",
        "nobody understands", "nobody cares", "no one cares",
        "feel so alone", "feeling so alone", "always alone",
        # self-hate / feeling like a burden
        "hate myself", "hate my life", "worthless", "useless anyway",
        "i am a burden", "i'm a burden", "im a burden", "a burden to everyone",
        "i am worthless", "i am useless", "i feel worthless", "i feel useless",
        "i feel like a burden", "feel like a burden",
        # explicitly saying depressed
        "i am depressed", "i feel depressed", "feeling depressed",
        "i have depression", "my depression", "i'm depressed", "im depressed",
        "i've been depressed",
        # everything feels wrong
        "everything feels off", "everything feels wrong",
        "feels off these days", "idk why but everything",
        "something is wrong with me", "what's wrong with me",
        # lost ability to feel happy
        "don't remember the last time i felt happy",
        "dont remember the last time i felt happy",
        "last time i genuinely felt happy",
        "can't remember the last time",
        "i genuinely felt happy",
        # wanting to disappear
        "scrolling through everyone's perfect life",
        "everyone's perfect life while mine",
        "everyone seems happy but me",
        "giving up", "want to give up", "want to disappear",
        "wanna disappear", "just wanna disappear",
        "want to run away from everything",
        "wanna run away", "just wanna run away",
        "wish i could disappear", "wish i could vanish",
        # tired of everything
        "so exhausted of pretending",
        "tired of pretending", "tired of faking",
        "tired of living", "tired of life", "tired of everything",
        "tired of fighting", "tired of trying",
        # anhedonia — loss of interest/pleasure
        "feel so heavy", "feels so heavy", "too heavy",
        "nothing feels exciting anymore",
        "nothing excites me anymore",
        "things i used to love", "used to love",
        "don't enjoy anything anymore", "dont enjoy anything anymore",
        "can't enjoy anything", "cant enjoy anything",
        "lost interest in everything", "lost interest in",
        "no joy", "no happiness", "lost my happiness",
        # energy loss
        "no energy to talk", "no energy to do anything",
        "no energy left", "don't have the energy",
        "dont have the energy", "no energy for",
        # isolation
        "just want to be alone", "just wanna be alone",
        "want to isolate", "isolating myself",
        "disconnected from everyone", "disconnected from the world",
        # various "not okay" forms
        "not fine at all", "actually not fine",
        "i'm not fine", "im not fine",
        "not okay at all", "not okay",
        "vibes are off", "off vibes",
        "no calls no messages", "no calls no texts",
        "overthinking again", "overthinking so much", "overthinker",
        # crying
        "can't stop crying", "cant stop crying", "keep crying",
        "been crying", "cried all night", "cried myself to sleep",
        # explicit sadness/despair
        "i feel so sad", "feeling so sad", "i am so sad",
        "i feel hopeless", "feeling hopeless", "i am hopeless",
        "i feel trapped", "feeling trapped", "trapped in my head",
        "i give up", "giving up on life", "given up",
        "no hope", "no hope left", "lost all hope",
        "no point", "no point anymore", "no point in anything",
        "no point in life", "pointless", "life is pointless",
        "life feels pointless", "everything is pointless",
    ]

    for phrase in hard_depressive:
        if phrase in t:
            return 0.90

    # clear positive/recovery phrases — strong enough to override the word-count below
    hard_positive = [
        "feeling amazing", "so happy today", "best day ever",
        "i am healed", "fully recovered", "i am recovering well",
        "i am healing", "things are getting better", "life is good",
        "so grateful", "grateful today", "i am grateful",
        "i am looking forward", "excited for tomorrow",
        "worked out fine", "everything worked out", "turned out fine",
        "turned out okay", "worked out okay", "ended up fine",
        "everything turned out", "it all worked out",
    ]
    for phrase in hard_positive:
        if phrase in t:
            return 0.10

    # fall back to counting negative vs positive words
    # we handle negation — "I'm not sad" should not count "sad" as a signal
    negative_words = [
        'sad', 'lonely', 'depressed', 'alone', 'cry', 'crying', 'cried',
        'suicide', 'suicidal', 'suicid', 'die', 'dying', 'dead', 'death',
        'kill', 'killing', 'harm', 'hurting', 'cutting',
        'worthless', 'hopeless', 'helpless', 'pointless', 'meaningless',
        'tired', 'pain', 'hurt', 'fail', 'failure', 'failing',
        'empty', 'emptiness', 'void', 'hollow', 'numb', 'numbness',
        'anxious', 'anxiety', 'anxiousness', 'panic',
        'useless', 'miserable', 'misery', 'despair', 'despairing',
        'overwhelmed', 'overwhelming', 'awful', 'exhausted', 'exhausting',
        'stuck', 'struggle', 'struggling', 'draining', 'drained',
        'grief', 'grieving', 'mess', 'pretending', 'pretend',
        'isolated', 'isolation', 'burden', 'suffocating',
        'invisible', 'heavy', 'shattered', 'broken', 'lost',
        'disconnected', 'trapped', 'down', 'low', 'depressive',
        'hopelessness', 'darkness', 'dark', 'bleak', 'devastating',
        'defeated', 'failure', 'loser', 'pathetic', 'worthlessness',
    ]
    negation_triggers = [
        "don't", "dont", "can't", "cant", "couldn't", "couldnt",
        "never", "no longer", "not ", "without", "barely", "hardly",
        "stopped", "stopped feeling", "not really", "not even",
    ]
    positive_words = [
        'happy', 'joy', 'great', 'awesome', 'good', 'love',
        'amazing', 'beautiful', 'glad', 'excited', 'motivated', 'hopeful',
        'improve', 'better', 'optimistic', 'strong', 'coping', 'bright',
        'growth', 'overcome', 'grateful', 'healing',
    ]

    neg_count = sum(1 for w in negative_words if re.search(r'\b' + w + r'\b', t))

    # for positive words, check if there's a negation word nearby before counting
    pos_count = 0
    for pw in positive_words:
        match = re.search(r'\b' + pw + r'\b', t)
        if match:
            idx = match.start()
            context_before = t[max(0, idx - 50):idx]
            if not any(neg in context_before for neg in negation_triggers):
                pos_count += 1

    # if neither positive nor negative words found, let the ML model decide
    if neg_count == 0 and pos_count == 0:
        return -1.0

    delta = neg_count - pos_count
    if delta > 0:
        return min(0.92, 0.50 + 0.15 * delta)
    elif delta < 0:
        return max(0.08, 0.50 + 0.15 * delta)
    else:
        return -1.0


def predict_depression(text, image_path):
    """
    Main prediction function — takes raw post text and an optional image path.
    Returns (result_dict, error_string). If there's an error, result_dict is None.

    The scoring works like this:
    - Text: heuristic score first, ML score as secondary (80/20 weighted)
    - Image: separate visual feature-based score
    - If both: combine as 70% text + 30% image
    """
    if not os.path.exists(MODEL_PATH) or not os.path.exists(VECTORIZER_PATH):
        return None, "Model not trained yet. Please upload a dataset and train the model first."

    try:
        model      = joblib.load(MODEL_PATH)
        vectorizer = joblib.load(VECTORIZER_PATH)

        text_score = None
        if text and text.strip():
            clean_text = preprocess_text(text)
            text_vec   = vectorizer.transform([clean_text])

            # get the probability of class 1 (depressed)
            if len(model.classes_) == 2 and 1 in model.classes_:
                class_1_idx = list(model.classes_).index(1)
                ml_score = float(model.predict_proba(text_vec)[0, class_1_idx])
            else:
                ml_score = float(model.predict_proba(text_vec)[0, -1])

            # heuristic takes priority when it returns a clear signal
            h_score    = _heuristic_score(text)
            text_score = (0.8 * h_score + 0.2 * ml_score) if h_score >= 0.0 else ml_score

        image_score = None
        if image_path and os.path.exists(image_path):
            image_score = process_image(image_path)

        # combine text and image scores if both are available
        if text_score is not None and image_score is not None:
            final_score = 0.7 * text_score + 0.3 * image_score
        elif text_score is not None:
            final_score = text_score
        elif image_score is not None:
            final_score = image_score
        else:
            return None, "Please provide text or an image."

        prediction = "Depressed" if final_score > 0.50 else "Not Depressed"
        severity   = get_severity_level(final_score)
        emotions   = get_emotion_breakdown(text) if text else {e: 0 for e in EMOTION_KEYWORDS}

        return {
            'prediction':  prediction,
            'confidence':  round(float(final_score), 4),
            'severity':    severity,
            'emotions':    emotions,
            'text_score':  round(float(text_score), 4)  if text_score  is not None else None,
            'image_score': round(float(image_score), 4) if image_score is not None else None,
        }, None

    except Exception as e:
        return None, f"Error during prediction: {str(e)}"
