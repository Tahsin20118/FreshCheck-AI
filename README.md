# FreshCheck AI - Fruit & Vegetable Quality Detection

A Django web application that tells you whether a fruit or vegetable is **healthy** or **rotten** from a photo, using a fine-tuned **ResNet50V2** deep-learning model (TensorFlow / Keras).

> Academic machine-learning project. The model was trained in the notebook `ML_project.ipynb`; this repository wraps it in a complete web application.

## Project overview

Upload an image, and FreshCheck AI returns the predicted class (for example *Apple - Rotten*), the condition, a confidence percentage, the top 3 predictions and the prediction time. Every analysis is saved to a private, per-user history and summarised in a dashboard with charts.

## Problem statement

Manually inspecting produce for spoilage is slow and subjective. This project explores whether an image classifier can automate a first-pass quality check, and packages the trained model as a usable web application rather than leaving it in a notebook.

## Objectives

- Train an image classifier for 14 kinds of produce, each in a Healthy and a Rotten condition (**28 classes**).
- Serve the trained model through a clean, testable inference service.
- Provide authentication, upload validation, prediction history and analytics.
- Keep the project reproducible and easy to run locally.

## Features

- User registration, login and logout (Django authentication, hashed passwords)
- Image upload with drag-and-drop, preview and client + server validation (JPG, JPEG, PNG, WEBP, max 10 MB)
- Prediction result: image, predicted class, Healthy/Rotten status, confidence bar, **top 3** predictions, date and time
- Low-confidence warning, and a note that confidence is not a guarantee
- Dashboard (totals, Healthy vs Rotten, activity over time, most analysed produce) - all computed from real database records
- Prediction history with filtering, pagination, detail pages and delete-with-confirmation
- Private by design: users can only see their own records and images
- Model loaded **once per process, lazily** (never during migrations or ordinary commands)
- Responsive Bootstrap 5 interface

## Technologies used

| Area | Tools |
|---|---|
| Backend | Python 3, Django 5.2 (LTS), Django ORM, SQLite |
| Machine learning | TensorFlow 2.21 / Keras 3.13, NumPy, Pillow |
| Frontend | HTML5, CSS3, Bootstrap 5, JavaScript, Chart.js |
| Tooling | Git, GitHub, VS Code |

## Machine learning model

| Item | Value |
|---|---|
| Architecture | ResNet50V2 (ImageNet weights, `include_top=False`, global average pooling) + Dropout(0.1) -> Dense(128, ReLU, L2) -> BatchNorm -> Dropout(0.1) -> Dense(28, softmax) |
| Input | 224 x 224 x 3 (RGB) |
| Output | 28 softmax probabilities |
| Loss / optimizer | Categorical cross-entropy / AdamW |
| Training | Stage 1: 5 epochs, base frozen, lr 1e-3. Stage 2: 5 epochs fine-tuning all layers, lr 1e-4 |
| Augmentation | rotation 40, shifts 0.2, shear 0.2, zoom 0.2, horizontal flip |
| Data | Kaggle *Fruit and Vegetable Disease (Healthy vs Rotten)*: 19,725 train / 5,630 validation / 2,836 test images (70/20/10 split) |
| Test accuracy | 94.29% after stage 1, **97.39%** after fine-tuning (test loss 0.2108) |

Classes (14 produce types x 2 conditions): Apple, Banana, Bellpepper, Carrot, Cucumber, Grape, Guava, Jujube, Mango, Orange, Pomegranate, Potato, Strawberry, Tomato - each `Healthy` or `Rotten`.

**Training notebook:** [notebooks/ML_project.ipynb](notebooks/ML_project.ipynb) (data preparation, training, fine-tuning, evaluation)

### Preprocessing (must match training)

```python
image = image.convert("RGB")
image = image.resize((224, 224))
array = np.asarray(image, dtype=np.float32) / 255.0   # pixel values in [0, 1]
array = np.expand_dims(array, axis=0)                  # shape (1, 224, 224, 3)
```

`tf.keras.applications.resnet_v2.preprocess_input` is deliberately **not** used - the model was trained on `1./255` rescaled pixels.

### Class mapping

`ml_model/class_names.json` maps `class name -> output index` (taken from `train_data.class_indices`). The application inverts it at runtime and validates that there are exactly 28 classes with unique indices 0-27. The file's order is never trusted and names are never re-sorted. Class names have the form `<Produce>__<Condition>` (double underscore).

## Project architecture

```
FreshCheck-AI/
├── manage.py
├── requirements.txt
├── README.md
├── .env.example
├── .gitignore
├── config/                      # Django project (settings, urls, wsgi/asgi)
├── accounts/                    # registration, login, logout
├── predictions/
│   ├── models.py                # Prediction model
│   ├── views.py                 # home, dashboard, upload, detail, history, delete, image
│   ├── forms.py                 # upload form with validation
│   ├── services/
│   │   ├── preprocessing.py     # image validation + preprocessing
│   │   └── predictor.py         # class mapping, lazy model loading, inference, top-3
│   ├── management/commands/check_model.py
│   └── tests/                   # automated tests
├── ml_model/
│   ├── class_names.json         # included
│   └── resnet_model.h5          # YOU add this (see below)
├── notebooks/
│   └── ML_project.ipynb         # model training and evaluation
├── templates/                   # Bootstrap 5 templates
├── static/                      # css, js, images
└── media/uploads/               # user uploads (git-ignored)
```

Inference lives in `predictions/services/`, separate from the views:

```python
from predictions.services.predictor import FruitQualityPredictor

result = FruitQualityPredictor().predict(uploaded_image)
# {"predicted_class": "...", "produce": "...", "condition": "Healthy|Rotten",
#  "confidence": 0.0-1.0, "top_predictions": [{"class": "...", "confidence": ...}, ...]}
```

## Installation

Requirements: **Python 3.10 - 3.13** and Git. (The model was trained with Python 3.13, TensorFlow 2.21.0, Keras 3.13.2; `requirements.txt` pins those versions.)

### 1. Get the code

```
git clone https://github.com/<your-username>/FreshCheck-AI.git
cd FreshCheck-AI
```

### 2. Create a virtual environment and install dependencies (Windows)

PowerShell:

```powershell
python -m venv venv
venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Command Prompt (cmd.exe):

```bat
python -m venv venv
venv\Scripts\activate.bat
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks the activation script, run once: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.

macOS / Linux: `python3 -m venv venv && source venv/bin/activate && pip install -r requirements.txt`

### 3. Configure the environment

```
copy .env.example .env
```

(macOS/Linux: `cp .env.example .env`.) The defaults work for local development (`DJANGO_DEBUG=True`). To generate your own secret key:

```
python -c "from django.core.management.utils import get_random_secret_key as g; print(g())"
```

and paste it into `DJANGO_SECRET_KEY` in `.env`.

### 4. Place the model file

Put the trained model here:

```
ml_model/resnet_model.h5
```

`class_names.json` is already in that folder. The `.h5` file (~273 MB) is **not stored in this repository's normal files** because GitHub rejects files over 100 MB - see [Model file and GitHub](#model-file-and-github).

### 5. Create the database and verify the model

```
python manage.py migrate
python manage.py check_model
```

`check_model` validates the class mapping, loads the model, checks that its output size is 28 and runs a test prediction. You can also test a real photo: `python manage.py check_model --image path\to\apple.jpg`

## How to run locally

```
python manage.py createsuperuser     # optional, for /admin/
python manage.py runserver
```

Open <http://127.0.0.1:8000/>. The first analysis after starting the server is slower because the model loads on first use; later analyses are fast.

## How to use the application

1. **Sign up** (or log in).
2. Open **Analyze**, drag in or browse for a photo of a single fruit or vegetable, check the preview and press **Analyze**.
3. Read the result: predicted class, Healthy/Rotten, confidence and the top 3 predictions.
4. Open the **Dashboard** for your statistics and charts, or **History** to revisit and delete past predictions.

Chart.js, Bootstrap and Bootstrap Icons are loaded from a CDN, so the pages need an internet connection in the browser.

## Screenshots

| Page | Screenshot |
|---|---|
| Home | `docs/screenshots/home.png` *(add yours)* |
| Analyze (upload + preview) | `docs/screenshots/upload.png` *(add yours)* |
| Result | `docs/screenshots/result.png` *(add yours)* |
| Dashboard | `docs/screenshots/dashboard.png` *(add yours)* |
| History | `docs/screenshots/history.png` *(add yours)* |

After adding images to `docs/screenshots/`, embed them with `![Home](docs/screenshots/home.png)`.

## Testing

Most tests mock the model, so the 273 MB file is not needed:

```
python manage.py test
```

The suite covers registration/login/logout and page protection, upload validation (extension, real image format, size, corruption), preprocessing, class-mapping validation, top-3 generation, Healthy/Rotten extraction, model-loading failures, prediction creation, history, ownership/authorization and deletion.

Optional integration test that loads the **real** model:

```powershell
$env:RUN_REAL_MODEL_TEST = "1"
python manage.py test predictions.tests.test_real_model
```

(cmd.exe: `set RUN_REAL_MODEL_TEST=1` then run the same command.)

## Model file and GitHub

GitHub blocks files larger than 100 MB, so `resnet_model.h5` (~273 MB) cannot be pushed normally. By default `.gitignore` excludes it so your push succeeds, and users place the file manually (step 4 above). Choose one of these ways to share it:

- **GitHub Release asset (recommended, free):** on your repository open *Releases -> Draft a new release*, attach `resnet_model.h5` (assets up to 2 GB are allowed), and link to it here in the README. Users download it into `ml_model/`.
- **Git LFS:** works, but free accounts have a small LFS storage/bandwidth quota (check GitHub's current limits), which a 273 MB file can use up after a few clones.
  ```
  git lfs install
  git lfs track "*.h5"
  ```
  Then delete the `ml_model/*.h5` line from `.gitignore` and run `git add .gitattributes .gitignore ml_model/resnet_model.h5`.
- **External hosting** (Google Drive, Hugging Face Hub): put the download link in this README.

**Model download:** [resnet_model.h5 (v1.0 release)](https://github.com/Tahsin20118/FreshCheck-AI/releases/download/v1.0/resnet_model.h5)

## Push to GitHub

Create an empty repository on GitHub (no README/.gitignore), then:

```
git init
git add .
git status
git commit -m "Initial commit: FreshCheck AI"
git branch -M main
git remote add origin https://github.com/<your-username>/FreshCheck-AI.git
git push -u origin main
```

Check `git status` before committing: `.env`, `db.sqlite3`, `venv/`, `media/uploads/*` and `resnet_model.h5` (unless you chose LFS) must **not** be listed.

## Known limitations

- **Closed set of 28 classes.** The model cannot say "this is not produce" - a photo of another fruit or an object still gets one of the 28 labels. Softmax confidence is not a calibrated probability of being correct.
- Trained on a single public dataset; performance on real-world photos (different lighting, backgrounds, several items in one frame) can be lower than the test accuracy.
- Phone photos are used as-is; EXIF rotation is not applied (matching the training preprocessing).
- The model is loaded per server process; with several worker processes each loads its own copy (~hundreds of MB of RAM).
- SQLite and the Django development server are meant for local use, not production.
- Native Windows TensorFlow runs on CPU, which is fine for single-image inference.

## Future improvements

- An "unknown / not produce" rejection option (out-of-distribution detection or a confidence threshold calibrated on held-out data)
- Probability calibration (temperature scaling) and Grad-CAM explanations
- Batch upload, CSV export of history, and a REST API
- Docker image and CI (GitHub Actions running the mocked test suite)
- Evaluation on a larger, more varied set of real photos

## Credits and academic context

- Dataset: *Fruit and Vegetable Disease (Healthy vs Rotten)* by muhammad0subhan on Kaggle.
- Base network: ResNet50V2 (He et al.), ImageNet weights via Keras Applications.
- Built as an academic machine-learning project demonstrating model training and deployment in a web application.
