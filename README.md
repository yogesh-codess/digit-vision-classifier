# DigitVision — Handwritten Digit Classifier

An end-to-end computer vision project with real image data, model selection, uncertainty-aware classification, robustness checks and a local interactive web application.

## Run (Windows PowerShell, Python 3.11 or 3.12)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe main.py
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe server.py
```

Open http://127.0.0.1:8000 in your browser. Stop the server with Ctrl+C. Linux/macOS: use `python3 -m venv .venv` and `.venv/bin/python`.

## Data and method

- Real data: 1,797 8×8 grayscale handwritten digit images distributed by scikit-learn (`load_digits`), derived from the UCI Optical Recognition of Handwritten Digits dataset. Pixels are in the range 0–16. [Dataset documentation](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html).
- 60% training, 20% validation, 20% test (stratified, seed 42).
- Fixed 0–16 pixel-range normalization inside the pipelines; compare logistic regression with RBF SVM by validation macro F1.
- Select an abstention confidence threshold on validation only, using a minimum confidence threshold of 0.65 and targeting 98% selective accuracy at at least 60% coverage when feasible. Report both accuracy and coverage on held-out test data.
- Test Gaussian pixel perturbations at standard deviations 1, 2 and 4. Report accuracy, macro F1, coverage and selective accuracy, not just a single aggregate.

## Interactive web application

Draw a digit on the 8×8 grid or load held-out examples, inspect predicted probabilities, abstentions, and the full confusion matrix. The local Python HTTP server listens only on loopback.

API: `POST /api/predict`, JSON object with a flat array `pixels` of 64 numeric values from 0–16. Invalid input receives a 400 response. A blank image abstains.

## Outputs

- `artifacts/metrics.json`: measured metrics and noise stress test.
- `artifacts/confusion_matrix.csv`: ten-class counts.
- `artifacts/samples.json`: a few held-out images.
- `artifacts/model.joblib`: trained model and frozen threshold (only load trusted artifacts).

## Limitations

An initial engineering smoke run identified a scaling weakness under pixel noise; fixed-range scaling replaced standardization. Treat the reported evaluation as a development benchmark, not a sealed independent benchmark. This small benchmark is not equivalent to arbitrary camera or scanned document OCR. Browser drawings and real documents can be out of distribution. Model probabilities are not guaranteed calibrated; abstention is not reliable out-of-distribution detection. No deep neural network training or deployment claims. Test samples are for demonstration, not for further model tuning. CI runs tests and training on Python 3.11/3.12.

## Verified local demonstration

| Metric | Result |
|---|---:|
| Test accuracy (all samples) | 99.17% |
| Macro F1 | 0.9917 |
| Coverage at frozen confidence threshold | 96.39% |
| Accuracy among accepted samples | 100% |
| Accuracy with severe simulated noise (SD 4) | 93.61% |

7 of 7 local tests passed, including real loopback HTTP requests for prediction and invalid input. On the 360-image development holdout, the RBF SVM had 357 correct predictions before abstention and accepted 347 of 360 images. These numbers are specific to this small benchmark and split. Browser drawing performance is not independently verified.

Full measured metrics: [demo_metrics.json](reports/demo_metrics.json). Local runtime versions: [environment.json](reports/environment.json). [GitHub Actions verification](https://github.com/yogesh-codess/digit-vision-classifier/actions/runs/53084896659): dependency installation, tests and the complete training workflow passed on Python 3.11 and 3.12.
