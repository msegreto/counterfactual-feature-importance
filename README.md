# Counterfactual Feature Importance

[English](#english) | [Italiano](#italiano)

## English

An experimental Python implementation of **counterfactual variation
frequency**, a heuristic that ranks features by how often they change across
generated counterfactual examples.

The score is not a causal attribution or an intrinsic measure of model
importance. It describes the counterfactuals produced under a specific model,
generator, dataset, and configuration.

### Academic origin

This project originated from an undergraduate thesis in Computer Engineering at
the University of Pisa, developed during the 2023/2024 academic year. The thesis
investigated explainable artificial intelligence for predictive maintenance,
using sensor measurements collected from an industrial bearing operated until
failure. Its analysis focused mainly on temperature and vibration features and
on recognizing different stages of component degradation.

AdaBoost, Multi-Layer Perceptron, and Random Forest classifiers were compared
using SHAP, impurity-based feature importance, and counterfactual explanations
generated with CFnow and DiCE. The main software contribution was a method that
aggregates local counterfactual changes into a global feature ranking by
measuring how frequently each feature varies.

This repository preserves that contribution while applying small correctness
and usability fixes. The thesis manuscript, confidential industrial dataset,
and original trained models are not included; the provided example uses
synthetic data and may differ from the original experiments.

### Requirements

- Python 3.12
- A classifier exposing `predict_proba` for the counterfactual methods

### Installation

Create and activate a virtual environment, then install the dependencies:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### Quick start

Run the self-contained example:

```bash
python example.py
```

The example generates a binary classification dataset with a fixed seed,
trains a Random Forest, generates counterfactuals with CFnow, and prints the
resulting feature ranking. No external dataset or pretrained model is required.

### Methods and classes

The names and overall structure in `additional_methods.py` intentionally remain
close to the original thesis code.

Functions:

- `probabilitaVariazioniFeature` ranks features by the fraction of
  counterfactual-difference rows in which they vary beyond a numerical
  tolerance.
- `featureImportance` prints and returns the impurity-based importance exposed
  by compatible scikit-learn models.
- `calcolo_CFnow` generates one CFnow counterfactual per factual sample, builds
  the difference dataset, and calls `probabilitaVariazioniFeature`.
- `generazione_CFnow` generates CFnow explanations and saves class
  probabilities, CounterShapley plots, and greedy-search plots.
- `generazioniDiCE` generates three DiCE counterfactuals per query and saves
  each factual-counterfactual group as CSV.
- `distanzaControfattuale` calculates the Euclidean distance between two
  samples.
- `diceMediaMediana` summarizes the mean and median percentage changes found in
  CSV files generated with DiCE.
- `calcolovariazioni` reports the signed feature differences between the first
  two rows of a DataFrame.

Classes:

- `FeatureImportancesAdditionalMethod` binds the additional analysis methods to
  a previously trained classifier.
- `RandomForestCustom` wraps a Random Forest with the additional methods and a
  TreeSHAP visualization method.
- `NeuralNetworkCustom` wraps a neural network with the additional methods and
  a KernelSHAP visualization method.
- `ADAboostCustom` wraps an AdaBoost ensemble with the additional methods and a
  KernelSHAP visualization method for the complete ensemble.

### Interpretation and limitations

Counterfactual variation frequency is an exploratory heuristic. Its output
depends on the counterfactual generator, search budget, mutable-feature
constraints, factual samples, feature correlations, numerical tolerances, and
generator randomness. It measures change frequency, not magnitude, direction,
causal effect, or intrinsic model importance.

The included CFnow methods currently treat every input feature as numeric.
CFnow 0.0.6 does not expose a hard wall-clock timeout or a dedicated random seed,
and numeric features whose value is exactly zero may remain unchanged. On first
import, CFnow may also ask NLTK to download WordNet; without network access this
can produce a warning but does not prevent the tabular example from running.

### Tests

Run the deterministic test suite with:

```bash
python -m pytest
```

The tests check the original public API while isolating deterministic logic from
CFnow's stochastic search.

### Project structure

```text
.
├── additional_methods.py
├── example.py
├── tests/
│   └── test_additional_methods.py
├── requirements.txt
├── LICENSE
└── README.md
```

### License

Released under the [MIT License](LICENSE).

---

## Italiano

Implementazione Python sperimentale della **frequenza di variazione
controfattuale**, un'euristica che ordina le feature in base alla frequenza con
cui cambiano negli esempi controfattuali generati.

Il punteggio non rappresenta un'attribuzione causale né una misura intrinseca
dell'importanza assegnata dal modello. Descrive i controfattuali prodotti con
uno specifico modello, generatore, dataset e configurazione.

### Origine accademica

Il progetto nasce da una tesi di laurea triennale in Ingegneria Informatica
sviluppata presso l'Università di Pisa nell'anno accademico 2023/2024. La tesi
studiava l'intelligenza artificiale spiegabile applicata alla manutenzione
predittiva, utilizzando misurazioni raccolte da un cuscinetto industriale fatto
funzionare fino alla rottura. L'analisi si concentrava principalmente sulle
caratteristiche di temperatura e vibrazione e sul riconoscimento dei diversi
stadi di degrado del componente.

Sono stati confrontati classificatori AdaBoost, Multi-Layer Perceptron e Random
Forest tramite SHAP, feature importance basata sull'impurità e spiegazioni
controfattuali generate con CFnow e DiCE. Il principale contributo software è un
metodo che aggrega le variazioni controfattuali locali in una classifica globale,
misurando la frequenza con cui cambia ogni feature.

Questa repository conserva tale contributo applicando soltanto piccole
correzioni di correttezza e usabilità. Il testo della tesi, il dataset industriale
riservato e i modelli originariamente addestrati non sono inclusi; l'esempio
fornito usa dati sintetici e può differire dagli esperimenti originali.

### Requisiti

- Python 3.12
- Un classificatore che esponga `predict_proba` per i metodi controfattuali

### Installazione

Creare e attivare un ambiente virtuale, quindi installare le dipendenze:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### Avvio rapido

Eseguire l'esempio autonomo:

```bash
python example.py
```

L'esempio genera un dataset di classificazione binaria con seed fisso, addestra
una Random Forest, genera controfattuali con CFnow e stampa la classifica delle
feature. Non sono necessari dataset esterni o modelli preaddestrati.

### Metodi e classi

I nomi e la struttura generale di `additional_methods.py` sono stati mantenuti
intenzionalmente vicini al codice originale della tesi.

Funzioni:

- `probabilitaVariazioniFeature` ordina le feature in base alla frazione di righe
  del dataset delle differenze in cui variano oltre una tolleranza numerica.
- `featureImportance` stampa e restituisce l'importanza basata sull'impurità
  esposta dai modelli scikit-learn compatibili.
- `calcolo_CFnow` genera un controfattuale CFnow per ogni sample, costruisce il
  dataset delle differenze e chiama `probabilitaVariazioniFeature`.
- `generazione_CFnow` genera spiegazioni CFnow e salva probabilità di classe,
  grafici CounterShapley e grafici della ricerca greedy.
- `generazioniDiCE` genera tre controfattuali DiCE per ogni query e salva ciascun
  gruppo factual-controfattuali in formato CSV.
- `distanzaControfattuale` calcola la distanza euclidea tra due sample.
- `diceMediaMediana` riassume media e mediana delle variazioni percentuali
  contenute nei CSV generati con DiCE.
- `calcolovariazioni` riporta le differenze con segno tra le feature delle prime
  due righe di un DataFrame.

Classi:

- `FeatureImportancesAdditionalMethod` collega i metodi di analisi aggiuntivi a
  un classificatore precedentemente addestrato.
- `RandomForestCustom` aggiunge a una Random Forest i metodi supplementari e una
  visualizzazione TreeSHAP.
- `NeuralNetworkCustom` aggiunge a una rete neurale i metodi supplementari e una
  visualizzazione KernelSHAP.
- `ADAboostCustom` aggiunge a un ensemble AdaBoost i metodi supplementari e una
  visualizzazione KernelSHAP riferita all'intero ensemble.

### Interpretazione e limiti

La frequenza di variazione controfattuale è un'euristica esplorativa. Il suo
risultato dipende dal generatore, dal budget di ricerca, dai vincoli sulle
feature modificabili, dai factual selezionati, dalle correlazioni, dalle
tolleranze numeriche e dalla casualità del generatore. Misura la frequenza delle
variazioni, non la loro ampiezza o direzione, né un effetto causale o
un'importanza intrinseca del modello.

I metodi CFnow inclusi trattano attualmente tutte le feature come numeriche.
CFnow 0.0.6 non espone un vero timeout complessivo né un seed dedicato e le
feature numeriche con valore esattamente zero possono rimanere invariate. Al
primo import CFnow può inoltre chiedere a NLTK di scaricare WordNet; in assenza
di rete può apparire un avviso, che non impedisce l'esecuzione dell'esempio
tabulare.

### Test

Eseguire la suite deterministica con:

```bash
python -m pytest
```

I test verificano l'API pubblica originale isolando la logica deterministica
dalla ricerca stocastica di CFnow.

### Struttura del progetto

```text
.
├── additional_methods.py
├── example.py
├── tests/
│   └── test_additional_methods.py
├── requirements.txt
├── LICENSE
└── README.md
```

### Licenza

Distribuito con [licenza MIT](LICENSE).
