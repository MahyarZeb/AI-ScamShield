from __future__ import annotations

import json
import re
import zipfile
from pathlib import Path
from urllib.parse import urlparse
from typing import Any

import joblib
import numpy as np
import pandas as pd
import requests
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
ARTIFACT_DIR = ROOT / "artifacts"
DATA_DIR.mkdir(exist_ok=True)
ARTIFACT_DIR.mkdir(exist_ok=True)

SMS_ZIP_URL = "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"
URL_CSV_URL = "https://raw.githubusercontent.com/RajaMuhammadAwais/phishing-url-dataset/master/phishing_url_dataset.csv"

TEXT_MODEL_PATH = ARTIFACT_DIR / "text_model.joblib"
URL_MODEL_PATH = ARTIFACT_DIR / "url_model.joblib"
METRICS_PATH = ARTIFACT_DIR / "evaluation.json"


def _download(url: str, destination: Path) -> None:
    if destination.exists() and destination.stat().st_size > 1000:
        return
    response = requests.get(url, timeout=120, headers={"User-Agent": "AI-ScamShield/1.0"})
    response.raise_for_status()
    destination.write_bytes(response.content)


def load_sms_dataset() -> pd.DataFrame:
    archive_path = DATA_DIR / "sms_spam_collection.zip"
    _download(SMS_ZIP_URL, archive_path)
    with zipfile.ZipFile(archive_path) as archive:
        filename = next((n for n in archive.namelist() if n.endswith("SMSSpamCollection")), None)
        if filename is None:
            raise RuntimeError("The UCI SMS dataset archive did not contain SMSSpamCollection.")
        raw = archive.read(filename).decode("utf-8", errors="replace")

    rows = []
    for line in raw.splitlines():
        parts = line.split("\t", 1)
        if len(parts) == 2 and parts[0].lower() in {"ham", "spam"}:
            rows.append((parts[1].strip(), 1 if parts[0].lower() == "spam" else 0))
    frame = pd.DataFrame(rows, columns=["text", "label"]).drop_duplicates()
    if len(frame) < 1000 or frame["label"].nunique() != 2:
        raise RuntimeError("The SMS dataset was downloaded but could not be parsed.")
    return frame


def load_url_dataset() -> pd.DataFrame:
    csv_path = DATA_DIR / "phishing_url_dataset.csv"
    _download(URL_CSV_URL, csv_path)
    frame = pd.read_csv(csv_path, on_bad_lines="skip")
    columns = {str(c).strip().lower(): c for c in frame.columns}
    url_col = columns.get("url")
    label_col = columns.get("label")
    if url_col is None or label_col is None:
        raise RuntimeError("URL dataset must contain URL and Label columns.")
    frame = frame[[url_col, label_col]].dropna()
    frame.columns = ["url", "raw_label"]
    frame["url"] = frame["url"].astype(str).str.strip()
    # Dataset documentation: 1 = legitimate, 0 = phishing.
    frame["label"] = pd.to_numeric(frame["raw_label"], errors="coerce")
    frame = frame.dropna(subset=["label"])
    frame["label"] = frame["label"].astype(int).map({1: 0, 0: 1})
    frame = frame[frame["url"].str.len().between(5, 300)]
    frame = frame.drop_duplicates(subset=["url"])
    if len(frame) < 1000 or frame["label"].nunique() != 2:
        raise RuntimeError("URL dataset has insufficient or unrecognized labels.")
    # Keep training practical on student laptops while retaining both classes.
    if len(frame) > 50000:
        frame = (
            frame.groupby("label", group_keys=False)
            .apply(lambda group: group.sample(n=min(len(group), 25000), random_state=42))
            .reset_index(drop=True)
        )
    return frame[["url", "label"]]


def _score_model(model, x_test, y_test) -> dict[str, Any]:
    predictions = model.predict(x_test)
    return {
        "accuracy": round(float(accuracy_score(y_test, predictions)), 4),
        "precision": round(float(precision_score(y_test, predictions, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, predictions, zero_division=0)), 4),
        "f1": round(float(f1_score(y_test, predictions, zero_division=0)), 4),
        "confusion_matrix": confusion_matrix(y_test, predictions, labels=[0, 1]).tolist(),
        "classification_report": classification_report(
            y_test, predictions, labels=[0, 1],
            target_names=["Legitimate/Ham", "Spam/Phishing"],
            output_dict=True, zero_division=0
        )
    }


def _train_text(frame: pd.DataFrame) -> tuple[Pipeline, dict]:
    x_train, x_test, y_train, y_test = train_test_split(
        frame["text"], frame["label"], test_size=0.2,
        random_state=42, stratify=frame["label"]
    )
    candidates = {
        "Logistic Regression": Pipeline([
            ("tfidf", TfidfVectorizer(
                lowercase=True, stop_words="english", ngram_range=(1, 2),
                min_df=2, max_features=50000, sublinear_tf=True
            )),
            ("model", LogisticRegression(max_iter=1200, class_weight="balanced"))
        ]),
        "Multinomial Naive Bayes": Pipeline([
            ("tfidf", TfidfVectorizer(
                lowercase=True, stop_words="english", ngram_range=(1, 2),
                min_df=2, max_features=50000
            )),
            ("model", MultinomialNB(alpha=0.35))
        ])
    }
    results = {}
    best_model, best_name, best_f1 = None, None, -1
    for name, model in candidates.items():
        model.fit(x_train, y_train)
        scores = _score_model(model, x_test, y_test)
        results[name] = scores
        if scores["f1"] > best_f1:
            best_model, best_name, best_f1 = model, name, scores["f1"]
    joblib.dump(best_model, TEXT_MODEL_PATH)
    return best_model, {"selected_model": best_name, "dataset_rows": len(frame), "candidates": results}


def _train_url(frame: pd.DataFrame) -> tuple[Pipeline, dict]:
    x_train, x_test, y_train, y_test = train_test_split(
        frame["url"], frame["label"], test_size=0.2,
        random_state=42, stratify=frame["label"]
    )
    candidates = {
        "Character TF-IDF + Logistic Regression": Pipeline([
            ("tfidf", TfidfVectorizer(
                analyzer="char", ngram_range=(3, 5), min_df=2,
                max_features=80000, sublinear_tf=True
            )),
            ("model", LogisticRegression(max_iter=1200, class_weight="balanced"))
        ]),
        "Character TF-IDF + Multinomial Naive Bayes": Pipeline([
            ("tfidf", TfidfVectorizer(
                analyzer="char", ngram_range=(3, 5), min_df=2,
                max_features=80000
            )),
            ("model", MultinomialNB(alpha=0.2))
        ])
    }
    results = {}
    best_model, best_name, best_f1 = None, None, -1
    for name, model in candidates.items():
        model.fit(x_train, y_train)
        scores = _score_model(model, x_test, y_test)
        results[name] = scores
        if scores["f1"] > best_f1:
            best_model, best_name, best_f1 = model, name, scores["f1"]
    joblib.dump(best_model, URL_MODEL_PATH)
    return best_model, {"selected_model": best_name, "dataset_rows": len(frame), "candidates": results}


def train_all(progress=None) -> dict:
    """Download datasets, compare models, select the best F1 model, and save artifacts."""
    if progress:
        progress(0.05, "Downloading and preparing the SMS dataset...")
    sms = load_sms_dataset()
    if progress:
        progress(0.30, f"Training text models on {len(sms):,} messages...")
    _, text_eval = _train_text(sms)
    if progress:
        progress(0.60, "Downloading and preparing the phishing URL dataset...")
    urls = load_url_dataset()
    if progress:
        progress(0.78, f"Training URL models on {len(urls):,} URLs...")
    _, url_eval = _train_url(urls)
    report = {
        "text": text_eval,
        "url": url_eval,
        "training_info": {
            "test_size": 0.20,
            "random_state": 42,
            "text_dataset": "UCI SMS Spam Collection",
            "url_dataset": "Phishing URL Dataset (GitHub repository; see README)",
            "positive_class_text": "Spam",
            "positive_class_url": "Phishing",
            "note": "Held-out random split. Dataset limitations and possible source overlap should be considered."
        }
    }
    METRICS_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    if progress:
        progress(1.0, "Training and evaluation completed.")
    return report


def artifacts_ready() -> bool:
    return all(p.exists() for p in (TEXT_MODEL_PATH, URL_MODEL_PATH, METRICS_PATH))


def load_models():
    if not artifacts_ready():
        raise FileNotFoundError("Models have not been trained yet. Open Model Lab and train them.")
    return joblib.load(TEXT_MODEL_PATH), joblib.load(URL_MODEL_PATH), json.loads(
        METRICS_PATH.read_text(encoding="utf-8")
    )


def _positive_probability(model, value: str) -> float:
    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba([value])[0]
        classes = list(model.classes_)
        return float(probabilities[classes.index(1)])
    return float(model.predict([value])[0])


def detect_text_indicators(text: str) -> list[str]:
    rules = [
        (r"\b(urgent|immediately|act now|within 24 hours|limited time|final warning)\b",
         "Uses urgent or pressure-based language"),
        (r"\b(won|winner|prize|reward|lottery|gift card|cash prize)\b",
         "Mentions an unexpected prize or financial reward"),
        (r"\b(password|pin|bank account|credit card|verify your account|otp|one time password)\b",
         "Mentions sensitive account or payment information"),
        (r"\b(click here|open this link|claim now|verify now|confirm details)\b",
         "Encourages the recipient to click, claim, or verify something"),
        (r"\b(free money|guaranteed income|easy income)\b",
         "Promises money or benefits that may be unrealistic"),
        (r"\b(job offer|work from home|registration fee|processing fee)\b",
         "Contains job or fee-related wording that may need verification")
    ]
    lowered = text.lower()
    found = [description for pattern, description in rules if re.search(pattern, lowered)]
    if re.search(r"https?://|www\.", lowered):
        found.append("Contains a web link")
    return list(dict.fromkeys(found))


def detect_url_indicators(value: str) -> list[str]:
    raw = value.strip()
    normalized = raw if re.match(r"^[a-z][a-z0-9+.-]*://", raw, re.I) else "http://" + raw
    parsed = urlparse(normalized)
    host = (parsed.hostname or "").lower()
    found = []
    if not host:
        return ["The URL does not contain a recognizable domain"]
    if re.fullmatch(r"\d{1,3}(?:\.\d{1,3}){3}", host):
        found.append("Uses an IP address instead of a normal domain name")
    if len(raw) > 75:
        found.append("Unusually long URL")
    if host.count(".") >= 3:
        found.append("Contains several subdomains")
    if "-" in host:
        found.append("Domain contains hyphens")
    if "@" in raw:
        found.append("Contains an @ symbol that can disguise the destination")
    if parsed.scheme.lower() != "https":
        found.append("Does not use HTTPS")
    if re.search(r"(login|verify|secure|account|update|banking|wallet)", raw.lower()):
        found.append("Contains words often used in account or verification lures")
    if re.search(r"\.(exe|scr|apk|bat)(?:$|\?)", raw.lower()):
        found.append("Points to a potentially risky executable file type")
    return found


def analyze(text: str, url: str, text_model, url_model) -> dict:
    text = (text or "").strip()
    url = (url or "").strip()
    if not text and not url:
        raise ValueError("Enter a message, a URL, or both.")

    components = []
    indicators = []
    probabilities = []
    if text:
        text_probability = _positive_probability(text_model, text)
        probabilities.append(text_probability)
        indicators.extend(detect_text_indicators(text))
        components.append({
            "type": "Text message",
            "positive_label": "Spam-like",
            "probability": round(text_probability, 4)
        })
    if url:
        normalized_url = url if re.match(r"^https?://", url, re.I) else "http://" + url
        url_probability = _positive_probability(url_model, normalized_url)
        probabilities.append(url_probability)
        indicators.extend(detect_url_indicators(normalized_url))
        components.append({
            "type": "URL",
            "positive_label": "Phishing-like",
            "probability": round(url_probability, 4)
        })

    unique_indicators = list(dict.fromkeys(indicators))
    # This is a transparent heuristic score, not a calibrated probability.
    base_score = max(probabilities)
    rule_adjustment = min(0.10, 0.02 * len(unique_indicators))
    risk_score = min(1.0, base_score + rule_adjustment)
    if risk_score >= 0.70:
        level = "High"
        classification = "Potentially suspicious"
    elif risk_score >= 0.40:
        level = "Medium"
        classification = "Needs caution"
    else:
        level = "Low"
        classification = "No strong suspicious signal detected"

    return {
        "classification": classification,
        "risk_level": level,
        "risk_score": round(risk_score * 100, 1),
        "model_probability": round(base_score * 100, 1),
        "rule_adjustment": round(rule_adjustment * 100, 1),
        "indicators": unique_indicators,
        "components": components,
        "text": text,
        "url": url
    }
