import json
import os

def create_notebook():
    notebook = {
        "cells": [
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "# MindLens: Hinglish Mental Health Signal Detector\n",
                    "\n",
                    "This notebook demonstrates the end-to-end Machine Learning and NLP pipeline for **MindLens**, a project to detect early signs of mental distress from Romanized Hindi-English mixed (Hinglish) social media posts.\n",
                    "\n",
                    "### Objectives:\n",
                    "1. Preprocess and normalize Hinglish code-switched text.\n",
                    "2. Build a baseline machine learning model using TF-IDF + Logistic Regression.\n",
                    "3. Fine-tune a deep learning transformer model (`bert-base-multilingual-cased`).\n",
                    "4. Evaluate and compare the models using Accuracy, F1-Score, Confusion Matrices, and ROC curves."
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "## 1. Imports and Environment Setup"
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "import os\n",
                    "import re\n",
                    "import sys\n",
                    "import json\n",
                    "import pickle\n",
                    "import pandas as pd\n",
                    "import numpy as np\n",
                    "import matplotlib.pyplot as plt\n",
                    "import seaborn as sns\n",
                    "\n",
                    "import torch\n",
                    "from sklearn.model_selection import train_test_split\n",
                    "from sklearn.feature_extraction.text import TfidfVectorizer\n",
                    "from sklearn.linear_model import LogisticRegression\n",
                    "from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_curve, auc\n",
                    "from sklearn.preprocessing import label_binarize\n",
                    "\n",
                    "from transformers import AutoTokenizer, AutoModelForSequenceClassification\n",
                    "from transformers import TrainingArguments, Trainer\n",
                    "\n",
                    "print(\"PyTorch CUDA Available:\", torch.cuda.is_available())\n",
                    "device = \"cuda\" if torch.cuda.is_available() else \"cpu\"\n",
                    "print(\"Using Device:\", device.upper())"
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "## 2. Preprocessing & Normalization Pipeline\n",
                    "\n",
                    "Hinglish text contains noise, non-standard spellings, URLs, and emojis. We need a specialized preprocessor to normalize common Roman Hindi variations."
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "# Normalization dictionary for Hinglish spelling variations\n",
                    "HINGLISH_NORMALIZATION_MAP = {\n",
                    "    \"bohot\": \"bahut\", \"boht\": \"bahut\", \"bhaut\": \"bahut\", \"bahoot\": \"bahut\",\n",
                    "    \"rha\": \"raha\", \"rhe\": \"raha\", \"rhi\": \"raha\",\n",
                    "    \"nhi\": \"nahi\", \"ni\": \"nahi\", \"nahii\": \"nahi\",\n",
                    "    \"acha\": \"accha\", \"achha\": \"accha\", \"ache\": \"accha\",\n",
                    "    \"gya\": \"gaya\", \"gye\": \"gaya\", \"gyi\": \"gaya\",\n",
                    "    \"dosto\": \"dost\", \"friends\": \"dost\", \"yaar\": \"dost\",\n",
                    "    \"mai\": \"main\", \"mujhe\": \"main\", \"mera\": \"main\",\n",
                    "    \"feeling\": \"feel\", \"anxiety\": \"stress\", \"depressed\": \"depression\", \"suicide\": \"marna\"\n",
                    "}\n",
                    "\n",
                    "def clean_text(text):\n",
                    "    if not isinstance(text, str):\n",
                    "        return \"\"\n",
                    "    text = text.lower()\n",
                    "    text = re.sub(r\"http\\S+|https\\S+|www\\.\\S+\", \"\", text)\n",
                    "    text = re.sub(r\"\\S+@\\S+\", \"\", text)\n",
                    "    text = re.sub(r\"@\\S+\", \"\", text)\n",
                    "    text = re.sub(r\"[^a-zA-Z0-9\\s']\", \" \", text)\n",
                    "    text = re.sub(r\"\\s+\", \" \", text).strip()\n",
                    "    \n",
                    "    # Spelling normalization\n",
                    "    words = text.split()\n",
                    "    normalized = [HINGLISH_NORMALIZATION_MAP.get(w, w) for w in words]\n",
                    "    return \" \".join(normalized)\n",
                    "\n",
                    "def custom_tokenizer(text):\n",
                    "    return clean_text(text).split()\n",
                    "\n",
                    "# Quick test\n",
                    "print(clean_text(\"Yaar bohot stress ho rha hai exam ka! @user123 https://test.com\"))"
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "## 3. Dataset Loading & Exploration"
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "# Load the generated synthetic Hinglish mental health dataset\n",
                    "df = pd.read_csv(\"../data/mental_health_hinglish.csv\")\n",
                    "print(\"Dataset Shape:\", df.shape)\n",
                    "print(\"\\nClass Distribution:\\n\", df['label'].value_counts())\n",
                    "print(\"\\nSample Data:\")\n",
                    "print(df.head(10))"
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "## 4. Train-Test Split"
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "df_train, df_test = train_test_split(df, test_size=0.2, random_state=42, stratify=df['label'])\n",
                    "print(f\"Train size: {len(df_train)}, Test size: {len(df_test)}\")\n",
                    "\n",
                    "X_train_cleaned = df_train['text'].apply(clean_text)\n",
                    "X_test_cleaned = df_test['text'].apply(clean_text)\n",
                    "y_train = df_train['label']\n",
                    "y_test = df_test['label']"
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "## 5. Model 1: Baseline (TF-IDF + Logistic Regression)\n",
                    "\n",
                    "Let's build a quick and efficient TF-IDF baseline classifier."
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "vectorizer = TfidfVectorizer(tokenizer=custom_tokenizer, max_features=5000, ngram_range=(1,2))\n",
                    "X_train_vec = vectorizer.fit_transform(X_train_cleaned)\n",
                    "X_test_vec = vectorizer.transform(X_test_cleaned)\n",
                    "\n",
                    "lr_model = LogisticRegression(max_iter=1000, random_state=42, class_weight='balanced')\n",
                    "lr_model.fit(X_train_vec, y_train)\n",
                    "\n",
                    "lr_preds = lr_model.predict(X_test_vec)\n",
                    "lr_probs = lr_model.predict_proba(X_test_vec)\n",
                    "print(\"Logistic Regression Accuracy:\", accuracy_score(y_test, lr_preds))\n",
                    "print(\"\\nClassification Report:\\n\", classification_report(y_test, lr_preds))"
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "## 6. Model 2: Fine-Tuning Multilingual BERT (mBERT)\n",
                    "\n",
                    "We fine-tune `bert-base-multilingual-cased` using the Hugging Face Trainer."
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "class HinglishDataset(torch.utils.data.Dataset):\n",
                    "    def __init__(self, encodings, labels):\n",
                    "        self.encodings = encodings\n",
                    "        self.labels = labels\n",
                    "    def __getitem__(self, idx):\n",
                    "        item = {key: torch.tensor(val[idx]) for key, val in self.encodings.items()}\n",
                    "        item['labels'] = torch.tensor(self.labels[idx])\n",
                    "        return item\n",
                    "    def __len__(self):\n",
                    "        return len(self.labels)\n",
                    "\n",
                    "model_name = \"bert-base-multilingual-cased\"\n",
                    "tokenizer = AutoTokenizer.from_pretrained(model_name)\n",
                    "\n",
                    "train_encodings = tokenizer(X_train_cleaned.tolist(), truncation=True, padding=True, max_length=128)\n",
                    "test_encodings = tokenizer(X_test_cleaned.tolist(), truncation=True, padding=True, max_length=128)\n",
                    "\n",
                    "train_dataset = HinglishDataset(train_encodings, y_train.tolist())\n",
                    "test_dataset = HinglishDataset(test_encodings, y_test.tolist())\n",
                    "\n",
                    "model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=3)\n",
                    "\n",
                    "epochs = 3 if torch.cuda.is_available() else 1\n",
                    "batch_size = 16 if torch.cuda.is_available() else 4\n",
                    "\n",
                    "training_args = TrainingArguments(\n",
                    "    output_dir=\"./bert_checkpoints\",\n",
                    "    num_train_epochs=epochs,\n",
                    "    per_device_train_batch_size=batch_size,\n",
                    "    per_device_eval_batch_size=batch_size,\n",
                    "    evaluation_strategy=\"epoch\",\n",
                    "    save_strategy=\"epoch\",\n",
                    "    logging_steps=10,\n",
                    "    learning_rate=2e-5,\n",
                    "    weight_decay=0.01,\n",
                    "    load_best_model_at_end=True,\n",
                    "    metric_for_best_model=\"eval_loss\",\n",
                    "    greater_is_better=False,\n",
                    "    save_total_limit=1,\n",
                    "    disable_tqdm=False,\n",
                    "    report_to=\"none\"\n",
                    ")\n",
                    "\n",
                    "def compute_metrics(eval_pred):\n",
                    "    logits, labels = eval_pred\n",
                    "    predictions = np.argmax(logits, axis=-1)\n",
                    "    acc = accuracy_score(labels, predictions)\n",
                    "    return {\"accuracy\": acc}\n",
                    "\n",
                    "trainer = Trainer(\n",
                    "    model=model,\n",
                    "    args=training_args,\n",
                    "    train_dataset=train_dataset,\n",
                    "    eval_dataset=test_dataset,\n",
                    "    compute_metrics=compute_metrics,\n",
                    ")\n",
                    "\n",
                    "trainer.train()"
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "## 7. mBERT Model Predictions & Probabilities"
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "def get_bert_predictions(model, tokenizer, texts):\n",
                    "    model.to(device)\n",
                    "    model.eval()\n",
                    "    preds, probs = [], []\n",
                    "    batch_size = 16\n",
                    "    for i in range(0, len(texts), batch_size):\n",
                    "        batch_texts = texts[i:i+batch_size]\n",
                    "        encodings = tokenizer(batch_texts, truncation=True, padding=True, max_length=128, return_tensors=\"pt\").to(device)\n",
                    "        with torch.no_grad():\n",
                    "            outputs = model(**encodings)\n",
                    "            batch_probs = torch.softmax(outputs.logits, dim=-1).cpu().numpy()\n",
                    "            batch_preds = np.argmax(batch_probs, axis=-1)\n",
                    "            preds.extend(batch_preds)\n",
                    "            probs.extend(batch_probs)\n",
                    "    return np.array(preds), np.array(probs)\n",
                    "\n",
                    "bert_preds, bert_probs = get_bert_predictions(model, tokenizer, X_test_cleaned.tolist())\n",
                    "print(\"mBERT Accuracy:\", accuracy_score(y_test, bert_preds))\n",
                    "print(\"\\nmBERT Classification Report:\\n\", classification_report(y_test, bert_preds))"
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "## 8. Comparative Visualizations"
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "# Plot Confusion Matrices side-by-side\n",
                    "labels = [\"Normal (0)\", \"Mild Distress (1)\", \"Severe Distress (2)\"]\n",
                    "fig, axes = plt.subplots(1, 2, figsize=(14, 6))\n",
                    "sns.heatmap(confusion_matrix(y_test, lr_preds), annot=True, fmt=\"d\", cmap=\"YlGnBu\", xticklabels=labels, yticklabels=labels, ax=axes[0])\n",
                    "axes[0].set_title(\"Baseline: TF-IDF + LR\")\n",
                    "axes[0].set_ylabel(\"Actual\")\n",
                    "axes[0].set_xlabel(\"Predicted\")\n",
                    "\n",
                    "sns.heatmap(confusion_matrix(y_test, bert_preds), annot=True, fmt=\"d\", cmap=\"YlGnBu\", xticklabels=labels, yticklabels=labels, ax=axes[1])\n",
                    "axes[1].set_title(\"Fine-tuned Multilingual BERT\")\n",
                    "axes[1].set_ylabel(\"Actual\")\n",
                    "axes[1].set_xlabel(\"Predicted\")\n",
                    "plt.tight_layout()\n",
                    "plt.show()"
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "# Plot ROC Curves\n",
                    "y_true_bin = label_binarize(y_test, classes=[0, 1, 2])\n",
                    "plt.figure(figsize=(10, 8))\n",
                    "colors = ['green', 'orange', 'red']\n",
                    "\n",
                    "for i in range(3):\n",
                    "    fpr, tpr, _ = roc_curve(y_true_bin[:, i], lr_probs[:, i])\n",
                    "    plt.plot(fpr, tpr, color=colors[i], linestyle='--', label=f'Baseline Class {i} (AUC = {auc(fpr, tpr):.2f})')\n",
                    "    \n",
                    "for i in range(3):\n",
                    "    fpr, tpr, _ = roc_curve(y_true_bin[:, i], bert_probs[:, i])\n",
                    "    plt.plot(fpr, tpr, color=colors[i], linestyle='-', label=f'mBERT Class {i} (AUC = {auc(fpr, tpr):.2f})')\n",
                    "\n",
                    "plt.plot([0, 1], [0, 1], 'k--')\n",
                    "plt.title('ROC Curves - Baseline vs mBERT')\n",
                    "plt.xlabel('False Positive Rate')\n",
                    "plt.ylabel('True Positive Rate')\n",
                    "plt.legend(loc='lower right')\n",
                    "plt.grid(True, linestyle=':')\n",
                    "plt.show()"
                ]
            }
        ],
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3 (ipykernel)",
                "language": "python",
                "name": "python3"
            },
            "language_info": {
                "name": "python"
            }
        },
        "nbformat": 4,
        "nbformat_minor": 4
    }
    
    os.makedirs("model", exist_ok=True)
    with open("model/mindlens_notebook.ipynb", "w") as f:
        json.dump(notebook, f, indent=4)
    print("Programmatically generated model/mindlens_notebook.ipynb successfully!")

if __name__ == "__main__":
    create_notebook()
