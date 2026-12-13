# SmartMove

Can a phone worn at the waist tell whether someone is sitting or standing? On the UCI HAR test set, my classifier mixed up these two postures 77 times. That accounts for just over half of its 148 mistakes.

SmartMove uses accelerometer and gyroscope measurements to recognize six activities. You can try walking, going up or down stairs, sitting, standing and lying down in the Streamlit app. The app, notebook and report are in French.

[Explore the notebook](SmartMove.ipynb) · [Read the report](docs/rapport.pdf) · [See the test predictions](artifacts/predictions_test.csv)

![SmartMove predicting walking for participant 2 and displaying seven sensor features](docs/demo.png)

## Try it locally

Use Python 3.12. The trained model and six examples are included.

```sh
git clone https://github.com/youssefjbeniani/smartmove.git
cd smartmove
python -m venv .venv
```

Activate the environment with `.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` on macOS and Linux.

```sh
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Open [localhost:8501](http://localhost:8501). Select **Importer un CSV** and upload [exemples.csv](artifacts/exemples.csv) to classify all six examples at once.

Each row represents 2.56 seconds of movement. The model expects 561 precomputed UCI HAR features in the order shown in the sample file. Raw phone recordings need the same preprocessing and feature extraction before the app can use them.

## Choosing the model

I wanted to know how well the model would work for someone it hadn't seen during training. Adjacent windows overlap by 50%, so a random split could put nearly identical movements on both sides of the evaluation. I kept each person's windows together using five-fold grouped cross-validation on 21 participants. The other nine participants formed the official test set.

| Model | Mean validation macro F1 | Test macro F1 |
| --- | ---: | ---: |
| Logistic regression | **0.9339** | 0.9500 |
| RBF SVM | 0.9311 | 0.9545 |
| Linear SVM | 0.9311 | **0.9615** |
| Random forest | 0.9166 | 0.9202 |
| K-nearest neighbors | 0.8920 | 0.9009 |

The app uses logistic regression (`C=0.1`). It had the highest validation score. The linear SVM scored higher on the 2,947 test windows, but switching models at that point would have used the test set to make a training decision.

One example worth looking at is **test window 43**. Participant 2 was sitting, and all five models predicted standing. In the [predictions file](artifacts/predictions_test.csv), these activities are coded as 4 and 5. The [notebook](SmartMove.ipynb) shows where the other errors occurred.

## Reproduce the comparison

```sh
python -m unittest discover -s tests -v
python train.py --jobs 2
```

The tests exercise the app and compare the saved model's predictions with every row in the test set. Training replaces the files in [artifacts/](artifacts/). Use `--out runs/local` to keep a separate run.

The notebook reads [results.json](artifacts/results.json) and recomputes the exploratory plots. To run it interactively, install JupyterLab with `python -m pip install jupyterlab` and run `jupyter lab SmartMove.ipynb` from the repository root.

## Data

J. Reyes-Ortiz, D. Anguita, A. Ghio, L. Oneto and X. Parra (2013). [Human Activity Recognition Using Smartphones](https://doi.org/10.24432/C54S4K). UCI Machine Learning Repository, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

The [compact archive](data/uci_har_features.zip) keeps the original feature tables, labels, participant IDs and documentation. It omits the raw signals. The sample CSV contains six test windows with numbered feature names to distinguish duplicate labels. To train from the full UCI archive, pass its path to `python train.py --data path/to/archive.zip`.
