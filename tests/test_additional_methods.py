from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import additional_methods
from additional_methods import (
    FeatureImportancesAdditionalMethod,
    calcolo_CFnow,
    calcolovariazioni,
    diceMediaMediana,
    distanzaControfattuale,
    featureImportance,
    probabilitaVariazioniFeature,
)


class ThresholdModel:
    feature_importances_ = np.array([0.75, 0.25])

    def predict_proba(self, values):
        first_feature = np.asarray(values, dtype=float)[:, 0]
        positive = (first_feature >= 0).astype(float)
        return np.column_stack((1.0 - positive, positive))


def test_probability_of_variation_preserves_original_ranking_logic():
    variations = pd.DataFrame(
        {
            "often": [0.0, 1.0, -2.0, 3.0],
            "sometimes": [0.0, 0.0, 0.5, 0.0],
            "stable": [0.0, 0.0, 0.0, 0.0],
        }
    )

    ranking = probabilitaVariazioniFeature(variations)

    assert list(ranking) == ["often", "sometimes", "stable"]
    assert ranking == pytest.approx(
        {"often": 0.75, "sometimes": 0.25, "stable": 0.0}
    )


def test_probability_of_variation_uses_a_numeric_tolerance():
    variations = pd.DataFrame({"feature": [0.0, 1e-10, 1e-4]})

    ranking = probabilitaVariazioniFeature(variations, atol=1e-8)

    assert ranking["feature"] == pytest.approx(1 / 3)


def test_probability_of_variation_rejects_empty_data():
    with pytest.raises(ValueError, match="at least one row"):
        probabilitaVariazioniFeature(pd.DataFrame(columns=["feature"]))


def test_feature_importance_prints_and_returns_a_ranked_series():
    data = pd.DataFrame(
        {"first": [0.0], "second": [1.0], "class": [0]}
    )

    ranking = featureImportance(ThresholdModel(), data, "class")

    assert ranking.index.tolist() == ["first", "second"]
    assert ranking.tolist() == [0.75, 0.25]


def test_calcolo_cfnow_uses_the_original_difference_dataset(monkeypatch):
    factuals = pd.DataFrame(
        {"first": [-1.0, 1.0], "second": [0.5, 0.5]}
    )

    def fake_find_tabular(*, factual, **_):
        counterfactual = factual.to_numpy(dtype=float).copy()
        counterfactual[0] *= -1
        return SimpleNamespace(cfs=[counterfactual])

    monkeypatch.setattr(additional_methods, "find_tabular", fake_find_tabular)
    ranking = calcolo_CFnow(ThresholdModel(), factuals)

    assert ranking == {"first": 1.0, "second": 0.0}


def test_calcolo_cfnow_reports_missing_counterfactual(monkeypatch):
    monkeypatch.setattr(
        additional_methods,
        "find_tabular",
        lambda **_: SimpleNamespace(cfs=[]),
    )

    with pytest.raises(RuntimeError, match="row 0"):
        calcolo_CFnow(
            ThresholdModel(),
            pd.DataFrame({"first": [-1.0], "second": [0.0]}),
        )


def test_original_wrapper_exposes_the_additional_methods():
    wrapper = FeatureImportancesAdditionalMethod(ThresholdModel())
    data = pd.DataFrame(
        {"first": [0.0], "second": [1.0], "class": [0]}
    )

    ranking = wrapper.featureimportance(data, "class")

    assert ranking.name == "impurity_feature_importance"


def test_counterfactual_distance_and_variation_helpers():
    first = pd.Series({"a": 0.0, "b": 0.0})
    second = pd.Series({"a": 3.0, "b": 4.0})
    data = pd.DataFrame([first, second])

    assert distanzaControfattuale(first, second) == 5.0
    pd.testing.assert_series_equal(calcolovariazioni(data), second - first)


def test_dice_mean_and_median_support_any_number_of_counterfactuals(tmp_path):
    first = pd.DataFrame(
        {"a": [10.0, 11.0, 12.0], "b": [20.0, 20.0, 24.0]}
    )
    second = pd.DataFrame(
        {"a": [10.0, 13.0], "b": [20.0, 18.0]}
    )
    first.to_csv(tmp_path / "counterfactual_1.csv", index=False)
    second.to_csv(tmp_path / "counterfactual_2.csv", index=False)

    result = diceMediaMediana(
        2,
        "counterfactual_",
        path1=f"{tmp_path}/",
    )

    assert result.columns.tolist() == ["median", "mean"]
    assert result.loc["a", "mean"] == pytest.approx(22.5)
