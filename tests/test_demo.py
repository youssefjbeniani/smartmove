import json
import unittest

import joblib
import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

from smartmove.data import ARTIFACTS, ROOT, load_split
from smartmove.evaluation import macro_f1


class DemoTests(unittest.TestCase):
    def setUp(self):
        self.app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
        self.assertFalse(self.app.exception)

    def test_switch_activity(self):
        self.assertEqual(self.app.metric[0].value, "Marcher")
        self.app.selectbox[0].set_value(5).run()
        self.assertEqual(self.app.metric[0].value, "Être allongé")

    def test_csv_upload_and_rejection(self):
        app = self.app
        app.radio[0].set_value("Importer un CSV").run()
        data = (ARTIFACTS / "exemples.csv").read_bytes()
        app.file_uploader[0].set_value(("batch.csv", data, "text/csv")).run()
        self.assertEqual(len(app.dataframe[0].value), 6)
        app.selectbox[0].set_value(2).run()
        self.assertEqual(app.metric[0].value, "Descendre un escalier")

        header, row, *_ = data.splitlines()
        first, second, tail = header.split(b",", 2)
        invalid = {
            "missing column": b"x,y\n1,2",
            "column order": b",".join([second, first, tail]) + b"\n" + row,
            "non-numeric": header + b"\nabc," + row.split(b",", 1)[1],
            "infinite": header + b"\ninf," + row.split(b",", 1)[1],
        }
        for reason, content in invalid.items():
            with self.subTest(reason=reason):
                app.file_uploader[0].set_value(("bad.csv", content, "text/csv")).run()
                self.assertFalse(app.exception)
                self.assertTrue(app.error)
                self.assertFalse(app.metric)


class ModelTests(unittest.TestCase):
    def test_held_out_predictions(self):
        train, test = load_split("train"), load_split("test")
        self.assertTrue(set(train.subjects).isdisjoint(test.subjects))
        results = json.loads((ARTIFACTS / "results.json").read_text(encoding="utf-8"))
        winner = results["winner"]
        model = joblib.load(ARTIFACTS / "pipeline.joblib")
        predictions = model.predict(test.X)
        saved = pd.read_csv(ARTIFACTS / "predictions_test.csv")
        np.testing.assert_array_equal(predictions, saved[winner])
        self.assertAlmostEqual(macro_f1(test.y, predictions), results["models"][winner]["f1_macro"])
