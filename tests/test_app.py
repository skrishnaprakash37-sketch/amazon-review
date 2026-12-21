import io
import unittest

from app import app


class SentimentAppTests(unittest.TestCase):
    def setUp(self):
        self.client = app.test_client()

    def test_homepage_and_bundled_dataset_load(self):
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"Analyze a review", response.data)

        dataset = self.client.get("/api/dataset").get_json()
        self.assertEqual(dataset["total"], 80)
        self.assertEqual(dataset["positive"], 40)
        self.assertEqual(dataset["negative"], 40)
        self.assertIn("f1", dataset["metrics"])

        download = self.client.get("/download/sample-dataset.csv")
        self.assertEqual(download.status_code, 200)
        self.assertIn("attachment", download.headers["Content-Disposition"])
        download.close()

    def test_predict_returns_binary_sentiment(self):
        response = self.client.post(
            "/api/predict",
            json={"review": "Excellent quality and works perfectly."},
        )
        self.assertEqual(response.status_code, 200)
        self.assertIn(response.get_json()["sentiment"], {"positive", "negative"})

    def test_upload_trains_model_from_review_and_label_headers(self):
        rows = [
            ("I love this excellent product", "positive"),
            ("Great quality and works perfectly", "positive"),
            ("Very happy with my purchase", "positive"),
            ("Fantastic value and easy to use", "positive"),
            ("I hate this awful product", "negative"),
            ("Poor quality and stopped working", "negative"),
            ("Very disappointed with this purchase", "negative"),
            ("Terrible value and hard to use", "negative"),
        ]
        csv_body = "review,sentiment\n" + "".join(
            f'"{review}","{sentiment}"\n' for review, sentiment in rows
        )
        response = self.client.post(
            "/api/upload",
            data={"file": (io.BytesIO(csv_body.encode()), "reviews.csv")},
            content_type="multipart/form-data",
        )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.get_json()["total"], 8)

    def test_upload_rejects_missing_label_class(self):
        csv_body = "review,sentiment\nGood item,positive\n" * 8
        response = self.client.post(
            "/api/upload",
            data={"file": (io.BytesIO(csv_body.encode()), "reviews.csv")},
            content_type="multipart/form-data",
        )
        self.assertEqual(response.status_code, 400)
        self.assertIn("positive and 4 negative", response.get_json()["error"])

    def test_predict_rejects_blank_review(self):
        response = self.client.post("/api/predict", json={"review": "  "})
        self.assertEqual(response.status_code, 400)


if __name__ == "__main__":
    unittest.main()
