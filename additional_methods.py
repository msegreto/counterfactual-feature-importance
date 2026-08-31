import json

import dice_ml
import numpy as np
import pandas as pd
import shap
from cfnow import find_tabular


def _predict_proba(model, columns):

    def predict(values):
        array = np.asarray(values, dtype=float)
        if array.ndim == 1:
            array = array.reshape(1, -1)
        if hasattr(model, "feature_names_in_"):
            values = pd.DataFrame(array, columns=columns)
        else:
            values = array
        return model.predict_proba(values)

    return predict


# Questo metodo ha come obbiettivo quello di vedere in che percentuale
# nel dataset la feature assume valori diversi da 0 in termini di frequenza.
# Questa funzione permette di ricreare una classifica di feature importance
# che segue la logica del metodo ".global_feature_importance" della libreria DiCE
# restituendo le feature ordinate per valore.
def probabilitaVariazioniFeature(dataset, atol=1e-8):
    if not isinstance(dataset, pd.DataFrame):
        raise TypeError("dataset must be a pandas DataFrame")
    if dataset.empty:
        raise ValueError("dataset must contain at least one row")

    counts = {}
    for col in dataset.columns:
        values = pd.to_numeric(dataset[col], errors="raise").to_numpy(dtype=float)
        counts[col] = (~np.isclose(values, 0.0, atol=atol, rtol=0.0)).mean()

    print("\nModel feature importance by probability of feature variation:\n")
    sorted_counts = sorted(counts.items(), key=lambda item: item[1], reverse=True)
    for col, count in sorted_counts:
        print(f"{col}: {count}")

    return dict(sorted_counts)


# Questo metodo ha come obbiettivo quello di stampare una feature importance del
# modello basata sulla impurity-based feature importance tramite il metodo del
# modello di scikit-learn ".feature_importances_".
def featureImportance(model, data, outcome):
    x = data.drop(outcome, axis=1)
    labels = x.columns
    if not hasattr(model, "feature_importances_"):
        print("Error: method .feature_importances_ is not defined for this model")
        return None

    feature_importances = np.asarray(model.feature_importances_, dtype=float)
    if len(feature_importances) != len(labels):
        raise ValueError(
            "model.feature_importances_ and data feature columns have different lengths"
        )

    sorted_indices = np.argsort(feature_importances)[::-1]
    print("\nModel impurity-based feature importance:\n")
    for position, index in enumerate(sorted_indices, start=1):
        print(f"{position}.{labels[index]}:\t {feature_importances[index]}")

    return pd.Series(
        feature_importances[sorted_indices],
        index=labels[sorted_indices],
        name="impurity_feature_importance",
    )


# Quello che fa il metodo è creare un dataset con tanti controfattuali quanti sono
# i sample di origine di sampled_data e poi calcola la probabilità con la quale
# si ha una variazione della feature nella generazione del controfattuale chiamando
# il metodo "probabilitaVariazioniFeature()".
def calcolo_CFnow(model, sampled_data, limit_seconds=1, atol=1e-8):
    cf_values = []
    predict_proba = _predict_proba(model, sampled_data.columns)
    for i in range(len(sampled_data)):
        cf_res = find_tabular(
            factual=sampled_data.iloc[i],
            feat_types={column: "num" for column in sampled_data.columns},
            has_ohe=False,
            model_predict_proba=predict_proba,
            limit_seconds=limit_seconds,
        )

        if len(cf_res.cfs) == 0:
            raise RuntimeError(f"CFnow did not find a counterfactual for row {i}")

        cf_value = np.asarray(cf_res.cfs[0], dtype=float)
        variation = cf_value - sampled_data.iloc[i].to_numpy(dtype=float)
        cf_values.append(variation)

    cf_df = pd.DataFrame(cf_values, columns=sampled_data.columns)
    return probabilitaVariazioniFeature(cf_df, atol=atol)


# Quello che il metodo fa è generare una serie di controfattuali a partire dal metodo
# find_tabular di CFnow salvando per ognuno negli opportuni percorsi sopra indicati
# il grafico di countershapley, il grafico greedy e la classe controfattuale.
def generazione_CFnow(
    model,
    sampled_data,
    path1="",
    path2="",
    path_class="",
    limit_seconds=5,
):
    generated = []
    predict_proba = _predict_proba(model, sampled_data.columns)
    for i in range(len(sampled_data)):
        cf_res = find_tabular(
            factual=sampled_data.iloc[i],
            feat_types={column: "num" for column in sampled_data.columns},
            has_ohe=False,
            model_predict_proba=predict_proba,
            limit_seconds=limit_seconds,
        )

        if len(cf_res.cfs) == 0:
            raise RuntimeError(f"CFnow did not find a counterfactual for row {i}")

        counterfactual = np.asarray(cf_res.cfs[0], dtype=float)
        probabilities = predict_proba([counterfactual])
        print(f"CF for row {i}: {counterfactual}\nCFclass: {probabilities}")

        data_to_save = {
            "CF": counterfactual.tolist(),
            "CFclass": probabilities.tolist(),
        }
        cf_class_path = f"{path_class}cf_class_{i}.json"
        with open(cf_class_path, "w", encoding="utf-8") as file:
            json.dump(data_to_save, file)

        countershapley_path = f"{path1}countershapley_{i}.png"
        cf_res.generate_counterplots(0).countershapley(countershapley_path)

        greedy_path = f"{path2}greedy_{i}.png"
        cf_res.generate_counterplots(0).greedy(greedy_path)
        generated.append(data_to_save)

    return generated


# Quello che fa il metodo è generare tre controfattuali per ogni sample di
# sampled_data e salvarli in un CSV insieme al sample di origine.
def generazioniDiCE(
    model,
    sampled_data,
    outcome,
    feature_to_vary=None,
    path1="",
):
    continuous_features = sampled_data.columns[
        sampled_data.columns != outcome
    ].tolist()
    if feature_to_vary is None:
        feature_to_vary = continuous_features

    data_interface = dice_ml.Data(
        dataframe=sampled_data,
        continuous_features=continuous_features,
        outcome_name=outcome,
    )
    model_interface = dice_ml.Model(model=model, backend="sklearn")
    explanation = dice_ml.Dice(data_interface, model_interface, method="random")

    query_instance = sampled_data.drop(columns=outcome)
    dice_exp = explanation.generate_counterfactuals(
        query_instance,
        total_CFs=3,
        desired_class="opposite",
        features_to_vary=feature_to_vary,
    )
    try:
        dice_exp.visualize_as_dataframe(show_only_changes=True)
    except ModuleNotFoundError as exc:
        if exc.name != "IPython":
            raise
        print("DiCE visualization skipped: IPython is not installed")

    saved_files = []
    for i, cf_example in enumerate(dice_exp.cf_examples_list, start=1):
        factual = pd.DataFrame(sampled_data.iloc[i - 1]).T
        concatenated_df = pd.concat([factual, cf_example.final_cfs_df])
        file_path = f"{path1}controfattuale_{i}.csv"
        concatenated_df.to_csv(path_or_buf=file_path, index=False)
        saved_files.append(file_path)

    return saved_files


def distanzaControfattuale(x, y):
    distance = np.sqrt(np.sum((x - y) ** 2))
    print(
        "\nEuclidean distance of the counterfactual from its original sample:",
        distance,
    )
    return distance


# Quello che fa il metodo è calcolare i valori di media e mediana della variazione
# percentuale di ogni feature dei controfattuali creati con generazioniDiCE.
def diceMediaMediana(len_, nomefile, path1=""):
    tot = pd.DataFrame()
    for i in range(1, len_ + 1):
        file_path = f"{path1}{nomefile}{i}.csv"
        df = pd.read_csv(file_path)
        if len(df) < 2:
            raise ValueError(f"{file_path} must contain a factual and a counterfactual")

        reference_row = df.iloc[0]
        denominator = reference_row.replace(0, np.nan)
        percentage_changes = ((df.iloc[1:] - reference_row) * 100) / denominator
        mean_changes = percentage_changes.replace(
            [float("inf"), float("-inf")], np.nan
        ).mean(axis=0)
        tot = pd.concat([tot, mean_changes], axis=1)

    median = tot.median(axis=1)
    mean = tot.mean(axis=1)

    print("\nMedian:\n")
    for feature, value in median.items():
        print(f"{feature}: {value}")

    print("\nMean:\n")
    for feature, value in mean.items():
        print(f"{feature}: {value}")

    return pd.DataFrame({"median": median, "mean": mean})


def calcolovariazioni(data):
    if len(data) < 2:
        raise ValueError("data must contain a factual and a counterfactual row")

    difference = data.iloc[1] - data.iloc[0]
    print("\nVariation:\n")
    for feature, value in difference.items():
        print(f"{feature}: {value}")
    return difference


class FeatureImportancesAdditionalMethod:
    def __init__(self, modello):
        self.classificatore = modello

    def featureimportance(self, data, outcome):
        return featureImportance(self.classificatore, data, outcome)

    def probability_of_variation_cfnow(self, sampled_data):
        return calcolo_CFnow(self.classificatore, sampled_data)

    def generazionecfnow(
        self,
        sampled_data,
        path1="",
        path2="",
        path_class="",
    ):
        return generazione_CFnow(
            self.classificatore,
            sampled_data,
            path1,
            path2,
            path_class,
        )

    def generazionidice(
        self,
        sampled_data,
        outcome,
        continuos_features=None,
        path1="",
    ):
        return generazioniDiCE(
            self.classificatore,
            sampled_data,
            outcome,
            continuos_features,
            path1,
        )


class RandomForestCustom:
    def __init__(self, modello):
        self.classificatore = modello
        self.additional_method = FeatureImportancesAdditionalMethod(modello)

    def shap(self, data):
        explainer = shap.TreeExplainer(self.classificatore)
        shap_values = explainer.shap_values(data)
        return shap.summary_plot(shap_values, data)


class NeuralNetworkCustom:
    def __init__(self, modello):
        self.classificatore = modello
        self.additional_method = FeatureImportancesAdditionalMethod(modello)

    def shap(self, data):
        explainer = shap.KernelExplainer(self.classificatore.predict_proba, data)
        shap_values = explainer.shap_values(data)
        return shap.summary_plot(shap_values, data)


class ADAboostCustom:
    def __init__(self, modello):
        self.classificatore = modello
        self.additional_method = FeatureImportancesAdditionalMethod(modello)

    def shap(self, data):
        explainer = shap.KernelExplainer(self.classificatore.predict_proba, data)
        shap_values = explainer.shap_values(data)
        return shap.summary_plot(shap_values, data)
