import csv
import io
import math
import os

from flask import Flask, jsonify, render_template, request, send_file
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline


ROOT = os.path.dirname(os.path.abspath(__file__))
SAMPLE_DATASET = os.path.join(ROOT, "data", "sample_reviews.csv")
LABEL_ALIASES = {
    "positive": "positive",
    "pos": "positive",
    "negative": "negative",
    "neg": "negative",
}

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 2 * 1024 * 1024
model_state = {}


def train_dataset(rows):
    if len(rows) < 8:
        raise ValueError("The dataset must contain at least 8 labeled reviews.")

    labels = [row["sentiment"] for row in rows]
    counts = {label: labels.count(label) for label in set(labels)}
    if set(counts) != {"positive", "negative"} or min(counts.values()) < 4:
        raise ValueError("Include at least 4 positive and 4 negative reviews.")

    reviews = [row["review"] for row in rows]
    test_count = max(2, math.ceil(len(rows) * 0.2))
    train_reviews, test_reviews, train_labels, test_labels = train_test_split(
        reviews,
        labels,
        test_size=test_count,
        random_state=42,
        stratify=labels,
    )

    evaluation_model = Pipeline(
        [
            ("features", TfidfVectorizer(stop_words="english", ngram_range=(1, 2))),
            ("classifier", LogisticRegression(max_iter=1000, random_state=42)),
        ]
    )
    evaluation_model.fit(train_reviews, train_labels)
    test_predictions = evaluation_model.predict(test_reviews)

    final_model = Pipeline(
        [
            ("features", TfidfVectorizer(stop_words="english", ngram_range=(1, 2))),
            ("classifier", LogisticRegression(max_iter=1000, random_state=42)),
        ]
    )
    final_model.fit(reviews, labels)
    model_state["model"] = final_model
    model_state["rows"] = rows
    model_state["metrics"] = {
        "accuracy": round(accuracy_score(test_labels, test_predictions), 4),
        "f1": round(
            f1_score(test_labels, test_predictions, pos_label="positive", zero_division=0),
            4,
        ),
        "test_size": len(test_labels),
    }


def parse_csv(file_stream):
    try:
        text = file_stream.read().decode("utf-8-sig")
    except UnicodeDecodeError as error:
        raise ValueError("Please upload a UTF-8 encoded CSV file.") from error

    reader = csv.DictReader(io.StringIO(text))
    if not reader.fieldnames:
        raise ValueError("The CSV must have a header row.")

    columns = {name.strip().lower(): name for name in reader.fieldnames if name}
    review_column = columns.get("review") or columns.get("text")
    sentiment_column = columns.get("sentiment") or columns.get("label")
    if not review_column or not sentiment_column:
        raise ValueError("CSV headers must include review (or text) and sentiment (or label).")

    rows = []
    for row in reader:
        review = (row.get(review_column) or "").strip()
        sentiment_value = (row.get(sentiment_column) or "").strip().lower()
        sentiment = LABEL_ALIASES.get(sentiment_value)
        if review and sentiment:
            rows.append({"review": review, "sentiment": sentiment})
    return rows


def dataset_summary():
    rows = model_state["rows"]
    positive = sum(row["sentiment"] == "positive" for row in rows)
    return {
        "total": len(rows),
        "positive": positive,
        "negative": len(rows) - positive,
        "examples": rows[:5],
        "metrics": model_state["metrics"],
    }


with open(SAMPLE_DATASET, "rb") as sample_file:
    train_dataset(parse_csv(sample_file))


@app.get("/")
def index():
    return render_template("index.html")


@app.get("/api/dataset")
def get_dataset():
    return jsonify(dataset_summary())


@app.get("/download/sample-dataset.csv")
def download_sample_dataset():
    return send_file(SAMPLE_DATASET, as_attachment=True, download_name="sample_reviews.csv")


@app.post("/api/upload")
def upload_dataset():
    uploaded_file = request.files.get("file")
    if uploaded_file is None or not uploaded_file.filename:
        return jsonify({"error": "Choose a CSV file to upload."}), 400
    if not uploaded_file.filename.lower().endswith(".csv"):
        return jsonify({"error": "Only CSV files are supported."}), 400

    try:
        rows = parse_csv(uploaded_file.stream)
        train_dataset(rows)
    except ValueError as error:
        return jsonify({"error": str(error)}), 400
    except (csv.Error, UnicodeError) as error:
        return jsonify({"error": "The CSV could not be read. Check its encoding and formatting."}), 400

    return jsonify(dataset_summary())


@app.post("/api/predict")
def predict():
    payload = request.get_json(silent=True) or {}
    review = payload.get("review", "")
    if not isinstance(review, str) or not review.strip():
        return jsonify({"error": "Enter a review to analyze."}), 400
    if len(review) > 5000:
        return jsonify({"error": "Reviews must be 5,000 characters or fewer."}), 400

    model = model_state["model"]
    prediction = model.predict([review.strip()])[0]
    probabilities = model.predict_proba([review.strip()])[0]
    classes = model.named_steps["classifier"].classes_
    confidence = float(probabilities[list(classes).index(prediction)])
    return jsonify({"sentiment": prediction, "confidence": round(confidence, 4)})


@app.errorhandler(413)
def request_too_large(_error):
    return jsonify({"error": "The uploaded CSV must be 2 MB or smaller."}), 413


if __name__ == "__main__":
    app.run(debug=os.environ.get("FLASK_DEBUG") == "1")
