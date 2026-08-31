"""Self-contained example using the original thesis wrapper API."""

import random

import numpy as np
import pandas as pd
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

from additional_methods import RandomForestCustom


RANDOM_SEED = 42


def build_example_data():
    values, labels = make_classification(
        n_samples=500,
        n_features=6,
        n_informative=3,
        n_redundant=1,
        n_classes=2,
        class_sep=1.4,
        random_state=RANDOM_SEED,
    )
    columns = [
        "temperature",
        "vibration",
        "load",
        "speed",
        "pressure",
        "noise",
    ]
    return pd.DataFrame(values, columns=columns), pd.Series(labels, name="class")


def main():
    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)

    features, target = build_example_data()
    x_train, x_test, y_train, _ = train_test_split(
        features,
        target,
        test_size=0.25,
        random_state=RANDOM_SEED,
        stratify=target,
    )

    # The model is fitted on arrays because CFnow calls predict_proba with arrays.
    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=5,
        random_state=RANDOM_SEED,
        n_jobs=1,
    )
    model.fit(x_train.to_numpy(), y_train.to_numpy())

    random_forest = RandomForestCustom(model)

    training_data = x_train.copy()
    training_data["class"] = y_train
    random_forest.additional_method.featureimportance(training_data, "class")

    # This is the thesis contribution: generate one counterfactual per factual
    # sample and rank features by how frequently they change.
    factuals = x_test.head(8)
    random_forest.additional_method.probability_of_variation_cfnow(factuals)


if __name__ == "__main__":
    main()
