# amazon-review

ReviewLens is a product review sentiment analysis website for the Week 3 ML project.

It uses a TF-IDF text feature pipeline and Scikit-learn logistic regression to predict positive or negative sentiment.

## Run locally

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python app.py
```

Open <http://127.0.0.1:5000>.

## Dataset

The app starts with [`data/sample_reviews.csv`](data/sample_reviews.csv), an original, balanced 80-row sample dataset. The website also lets you upload your own labeled CSV (up to 2 MB). Uploads are processed in memory and are not written to disk.

CSV headers must be `review,sentiment` or `text,label`. Sentiment values may be `positive` / `negative` or `pos` / `neg`. Provide at least 4 rows in each class. The training data is split into training and held-out test sets; accuracy and positive-class F1 are shown in the dashboard. The final model is then trained on all rows for review predictions.

## Test

```powershell
python -m unittest discover -s tests
```
