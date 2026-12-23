"""Run with: pytest"""
import joblib
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from src.config import MODEL_PATH, ROOT, SAMPLE_PATH
from src.data import add_features, validate
from src.predict import predict

sample = pd.read_csv(SAMPLE_PATH)


def test_add_features():
    out = add_features(pd.DataFrame({"Time": [3600 * 25], "Amount": [0.0]}))
    assert out.Hour[0] == 1 and out.LogAmount[0] == 0


@pytest.mark.parametrize("bad", [
    sample.drop(columns="V1"), sample.head(0),
    sample.assign(Amount=-1), sample.assign(V2="abc"),
])
def test_bad_input_is_rejected(bad):
    with pytest.raises(ValueError):
        validate(bad)


def test_model_scores_are_valid():
    out = predict(joblib.load(MODEL_PATH), sample, 0.5)
    assert len(out) == len(sample) and out.fraud_score.between(0, 1).all()


def test_app_predicts_without_errors():
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=90).run()
    app.button[0].click().run()
    assert not app.exception
