# MindLens: Hinglish Mental Health Signal Detector

MindLens is an end-to-end Natural Language Processing (NLP) and Machine Learning project designed to detect early signals of mental distress (such as stress, anxiety, and depression) from Hinglish (code-switched Hindi-English) social media text. The project features a custom Hinglish preprocessing normalization engine, a model pipeline containing a TF-IDF baseline and a fine-tuned multilingual BERT model, and a premium React.js dashboard with a FastAPI backend server.

---

## 📂 Project Structure

```
MindLens/
├── data/
│   ├── dataset_generation.py          # Programmatic generator for Hinglish mental health texts
│   └── mental_health_hinglish.csv     # Synthesized Hinglish dataset (~700 samples, 3 classes)
├── model/
│   ├── preprocess.py                  # Normalization mapping and custom tokenizer
│   ├── train.py                       # Fits TF-IDF Baseline & fine-tunes mBERT
│   ├── evaluate.py                    # Evaluates predictions, outputs reports, and plots graphs
│   ├── generate_notebook.py           # Programmatically outputs the Jupyter Notebook
│   ├── mindlens_notebook.ipynb        # Clean Jupyter notebook documenting the pipeline
│   ├── training_metrics.json          # Extracted precision, recall, and f1 scores
│   ├── confusion_matrix.png           # Comparative side-by-side confusion matrices
│   └── roc_curve.png                  # Comparative Receiver Operating Characteristic curves
├── backend/
│   ├── app.py                         # FastAPI web backend API
│   └── static/                        # Hosts static assets (metrics & plots) for frontend use
├── frontend/
│   ├── index.html                     # Vite main HTML template
│   ├── package.json                   # React project dependencies
│   ├── vite.config.js                 # Vite configurations
│   └── src/
│       ├── main.jsx                   # React application entrypoint
│       ├── App.jsx                    # Top-level page container with navigation tabs
│       ├── index.css                  # Modern calming design theme and animations
│       └── components/
│           ├── Header.jsx             # Calming application navbar banner
│           ├── Detector.jsx           # Hinglish analyzer, gauge indicators, and advice cards
│           ├── Analytics.jsx          # Metric cards and evaluation graphics
│           └── Resources.jsx          # Interactive box-breathing exercise & crisis helplines
├── requirements.txt                   # Root Python dependencies
└── README.md                          # Project documentation
```

---

## 🧠 Dataset & Preprocessing

### Distress Categories
1. **Normal (`0`)**: General discussions, positive daily highlights, and career announcements.
2. **Mild Distress (`1`)**: Overthinking, exams/work overload, burnout, sleep disruptions, and mild anxiety.
3. **Severe Distress (`2`)**: Hopelessness, depression, suicidal thoughts, panic attacks, and severe isolation.

### Preprocessing Engine
Hinglish text features extensive Roman Hindi slang and variable spellings. The module `model/preprocess.py` cleans URLs, usernames, emojis, and normalizes spelling variations to standard tokens:
* *bohot/boht/bhaut/bahoot* → **bahut**
* *rha/rhe/rhi* → **raha**
* *nhi/ni/nahii* → **nahi**
* *feelings/feeling* → **feel**

---

## ⚡ ML Models & Evaluation

1. **Baseline Model**: Text is tokenized using the custom tokenizer, vectorized using **TF-IDF** (ngram_range 1-2), and classified using **Logistic Regression** (with balanced class weights).
2. **Deep Learning Model**: Fine-tunes a Pretrained **Multilingual BERT** (`bert-base-multilingual-cased`) model using PyTorch and Hugging Face's `Trainer` API.

---

## 🚀 How to Run the Project

### Prerequisites
* Python 3.8+
* Node.js (with npm)

### 1. Environment Setup & Model Training
First, install the Python package requirements:
```bash
pip install -r requirements.txt
```

Train the models (this will generate the dataset, train both baseline and mBERT models, and export the evaluation plots):
```bash
python model/train.py
python model/evaluate.py
```

### 2. Start the Backend API
Run the FastAPI application locally:
```bash
uvicorn backend.app:app --host 0.0.0.0 --port 8000 --reload
```
The API Swagger documentation will be available at `http://localhost:8000/docs`.

### 3. Start the React Frontend
Navigate to the frontend folder, install npm dependencies, and start the development server:
```bash
cd frontend
npm install
npm run dev
```
Open `http://localhost:5173` in your browser.

---

## 🌐 Live Deploy (Free Tier)

The app is deployed with two free services:

| Part | Service | Notes |
| --- | --- | --- |
| Backend API | [Render](https://render.com) free web service | 512 MB RAM. Sleeps after 15 minutes with no traffic, and the first request then takes about 1 minute. |
| Frontend | [Vercel](https://vercel.com) Hobby plan | Static build of the Vite app. |

The deployed API uses the **baseline model** only. The mBERT weights are about 2 GB, so they are not in the repo. If a client asks for `model_type: "mbert"`, the API falls back to the baseline automatically.

### Files used by the deploy
* `render.yaml`: Render blueprint (build and start commands).
* `requirements-deploy.txt`: small dependency list without torch and transformers.
* `model/train_baseline_only.py`: trains and saves `backend/baseline_model.pkl` and `backend/tfidf_vectorizer.pkl`. Run it again if the dataset changes.

### Backend on Render
1. Sign in to Render with GitHub and choose **New > Blueprint**.
2. Select the `MindLens` repo. Render reads `render.yaml` and creates the `mindlens-api` service.
3. Copy the service URL, for example `https://mindlens-api.onrender.com`.
4. Check `https://mindlens-api.onrender.com/` and `https://mindlens-api.onrender.com/docs`.

### Frontend on Vercel
1. Sign in to Vercel with GitHub and choose **Add New > Project**.
2. Import the `MindLens` repo and set **Root Directory** to `frontend`.
3. Add the environment variable `VITE_API_BASE_URL` with the Render URL from above.
4. Deploy. The local fallback is `http://localhost:8000` when the variable is not set.

---

## 🛡️ Crisis Helpline Warning
This application is designed for research, screening, and educational purposes. It is **not** a diagnostic clinical tool. If you or someone you know is going through a mental health crisis, please reach out immediately to one of the helplines listed in the **Wellness Resources** tab.
