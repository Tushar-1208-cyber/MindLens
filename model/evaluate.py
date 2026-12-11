import os
import sys
import json
import pickle
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Add parent directory to path for imports
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from model.preprocess import clean_text, custom_tokenizer

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_curve,
    auc
)
from sklearn.preprocessing import label_binarize

import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

def load_baseline():
    print("Loading Baseline model...")
    with open("model/baseline_model.pkl", "rb") as f:
        model = pickle.load(f)
    with open("model/tfidf_vectorizer.pkl", "rb") as f:
        vectorizer = pickle.load(f)
    return model, vectorizer

def load_bert():
    print("Loading fine-tuned mBERT model...")
    model_path = "./model/bert_mindlens"
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"mBERT model directory not found at {model_path}")
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForSequenceClassification.from_pretrained(model_path)
    return model, tokenizer

def get_bert_predictions(model, tokenizer, texts, device="cpu"):
    model.to(device)
    model.eval()
    
    preds = []
    probs = []
    
    # Process in batches to avoid OOM
    batch_size = 16
    for i in range(0, len(texts), batch_size):
        batch_texts = texts[i:i+batch_size]
        encodings = tokenizer(
            batch_texts,
            truncation=True,
            padding=True,
            max_length=128,
            return_tensors="pt"
        ).to(device)
        
        with torch.no_grad():
            outputs = model(**encodings)
            logits = outputs.logits
            batch_probs = torch.softmax(logits, dim=-1).cpu().numpy()
            batch_preds = np.argmax(batch_probs, axis=-1)
            
            preds.extend(batch_preds)
            probs.extend(batch_probs)
            
    return np.array(preds), np.array(probs)

def plot_confusion_matrices(y_true, lr_preds, bert_preds, save_dir):
    print("Plotting Confusion Matrices...")
    labels = ["Normal (0)", "Mild Distress (1)", "Severe Distress (2)"]
    
    lr_cm = confusion_matrix(y_true, lr_preds)
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    # Plot baseline
    sns.heatmap(lr_cm, annot=True, fmt="d", cmap="YlGnBu", xticklabels=labels, yticklabels=labels, ax=axes[0])
    axes[0].set_title("Baseline: TF-IDF + Logistic Regression")
    axes[0].set_ylabel("Actual Label")
    axes[0].set_xlabel("Predicted Label")
    
    # Plot mBERT if available
    if bert_preds is not None:
        bert_cm = confusion_matrix(y_true, bert_preds)
        sns.heatmap(bert_cm, annot=True, fmt="d", cmap="YlGnBu", xticklabels=labels, yticklabels=labels, ax=axes[1])
        axes[1].set_title("Fine-tuned Multilingual BERT")
        axes[1].set_ylabel("Actual Label")
        axes[1].set_xlabel("Predicted Label")
    else:
        axes[1].text(0.5, 0.5, "mBERT Not Available", ha='center', va='center', fontsize=14)
        axes[1].set_title("Fine-tuned Multilingual BERT")
        
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "confusion_matrix.png"), dpi=300)
    plt.close()

def plot_roc_curves(y_true, lr_probs, bert_probs, save_dir):
    print("Plotting ROC Curves...")
    n_classes = 3
    y_true_bin = label_binarize(y_true, classes=[0, 1, 2])
    
    plt.figure(figsize=(10, 8))
    colors = ['green', 'orange', 'red']
    labels = ["Normal (0)", "Mild Distress (1)", "Severe Distress (2)"]
    
    # Plot baseline lines (dashed)
    for i in range(n_classes):
        fpr, tpr, _ = roc_curve(y_true_bin[:, i], lr_probs[:, i])
        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, color=colors[i], linestyle='--', alpha=0.7,
                 label=f'Baseline {labels[i]} (AUC = {roc_auc:.2f})')
                 
    # Plot BERT lines (solid)
    if bert_probs is not None:
        for i in range(n_classes):
            fpr, tpr, _ = roc_curve(y_true_bin[:, i], bert_probs[:, i])
            roc_auc = auc(fpr, tpr)
            plt.plot(fpr, tpr, color=colors[i], linestyle='-', linewidth=2,
                     label=f'mBERT {labels[i]} (AUC = {roc_auc:.2f})')
                     
    plt.plot([0, 1], [0, 1], 'k--', lw=1)
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic (ROC) Comparison')
    plt.legend(loc="lower right")
    plt.grid(True, linestyle=':', alpha=0.6)
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "roc_curve.png"), dpi=300)
    plt.close()

def main():
    # Load dataset to split the same test set
    dataset_path = "data/mental_health_hinglish.csv"
    if not os.path.exists(dataset_path):
        print(f"Error: Dataset not found at {dataset_path}.")
        sys.exit(1)
        
    df = pd.read_csv(dataset_path)
    _, df_test = train_test_split(df, test_size=0.2, random_state=42, stratify=df['label'])
    
    X_test = df_test['text'].apply(clean_text).tolist()
    y_test = df_test['label'].tolist()
    
    # 1. Evaluate Baseline
    lr_model, vectorizer = load_baseline()
    X_test_vec = vectorizer.transform(X_test)
    lr_preds = lr_model.predict(X_test_vec)
    lr_probs = lr_model.predict_proba(X_test_vec)
    
    lr_acc = accuracy_score(y_test, lr_preds)
    lr_report = classification_report(y_test, lr_preds, output_dict=True)
    
    # 2. Evaluate BERT
    bert_preds = None
    bert_probs = None
    bert_acc = 0.0
    bert_report = {}
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Inference device for BERT: {device.upper()}")
    
    try:
        bert_model, bert_tokenizer = load_bert()
        bert_preds, bert_probs = get_bert_predictions(bert_model, bert_tokenizer, X_test, device)
        bert_acc = accuracy_score(y_test, bert_preds)
        bert_report = classification_report(y_test, bert_preds, output_dict=True)
        print(f"BERT Accuracy: {bert_acc:.4f}")
    except Exception as e:
        print(f"mBERT Evaluation skipped or failed: {e}")
        
    # Directories to save outputs
    os.makedirs("model", exist_ok=True)
    os.makedirs("backend/static", exist_ok=True)
    
    # 3. Create Plots
    plot_confusion_matrices(y_test, lr_preds, bert_preds, "model")
    plot_confusion_matrices(y_test, lr_preds, bert_preds, "backend/static")
    
    plot_roc_curves(y_test, lr_probs, bert_probs if bert_probs is not None else None, "model")
    plot_roc_curves(y_test, lr_probs, bert_probs if bert_probs is not None else None, "backend/static")
    
    # 4. Save JSON Metrics
    metrics = {
        "baseline": {
            "accuracy": lr_acc,
            "report": lr_report
        },
        "mbert": {
            "accuracy": bert_acc,
            "report": bert_report if bert_preds is not None else None
        }
    }
    
    with open("model/training_metrics.json", "w") as f:
        json.dump(metrics, f, indent=4)
    with open("backend/static/training_metrics.json", "w") as f:
        json.dump(metrics, f, indent=4)
        
    print("Evaluation completed. Plots and metrics saved successfully in /model and /backend/static.")

if __name__ == "__main__":
    main()
