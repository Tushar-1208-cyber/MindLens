import os
import sys
import pickle
import pandas as pd
import numpy as np

# Add parent directory or model directory to path if needed for import
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from model.preprocess import clean_text, custom_tokenizer

import torch
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

from transformers import AutoTokenizer, AutoModelForSequenceClassification
from transformers import TrainingArguments, Trainer

class HinglishDataset(torch.utils.data.Dataset):
    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = labels

    def __getitem__(self, idx):
        item = {key: torch.tensor(val[idx]) for key, val in self.encodings.items()}
        item['labels'] = torch.tensor(self.labels[idx])
        return item

    def __len__(self):
        return len(self.labels)

def train_baseline(df_train, df_test):
    print("\n=== Training TF-IDF + Logistic Regression Baseline ===")
    
    # Preprocess text
    X_train = df_train['text'].apply(clean_text)
    y_train = df_train['label']
    X_test = df_test['text'].apply(clean_text)
    y_test = df_test['label']
    
    # Vectorizer
    print("Vectorizing text with TF-IDF...")
    vectorizer = TfidfVectorizer(tokenizer=custom_tokenizer, max_features=5000, ngram_range=(1,2))
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)
    
    # Model
    model = LogisticRegression(max_iter=1000, random_state=42, class_weight='balanced')
    model.fit(X_train_vec, y_train)
    
    # Evaluate
    preds = model.predict(X_test_vec)
    acc = accuracy_score(y_test, preds)
    print(f"Baseline Accuracy: {acc:.4f}")
    print("\nClassification Report:\n", classification_report(y_test, preds))
    
    # Save model and vectorizer
    os.makedirs("model", exist_ok=True)
    os.makedirs("backend", exist_ok=True)
    
    with open("model/baseline_model.pkl", "wb") as f:
        pickle.dump(model, f)
    with open("model/tfidf_vectorizer.pkl", "wb") as f:
        pickle.dump(vectorizer, f)
        
    # Copy to backend folder for ease of deployment
    with open("backend/baseline_model.pkl", "wb") as f:
        pickle.dump(model, f)
    with open("backend/tfidf_vectorizer.pkl", "wb") as f:
        pickle.dump(vectorizer, f)
        
    print("Baseline model and vectorizer saved successfully.")
    return model, vectorizer

def train_bert(df_train, df_test):
    print("\n=== Fine-Tuning Multilingual BERT (bert-base-multilingual-cased) ===")
    
    # Preprocess text
    X_train = df_train['text'].apply(clean_text).tolist()
    y_train = df_train['label'].tolist()
    X_test = df_test['text'].apply(clean_text).tolist()
    y_test = df_test['label'].tolist()
    
    model_name = "bert-base-multilingual-cased"
    
    # Tokenizer
    print(f"Loading tokenizer: {model_name}")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    
    # Tokenize data
    print("Tokenizing datasets...")
    train_encodings = tokenizer(X_train, truncation=True, padding=True, max_length=128)
    test_encodings = tokenizer(X_test, truncation=True, padding=True, max_length=128)
    
    # Datasets
    train_dataset = HinglishDataset(train_encodings, y_train)
    test_dataset = HinglishDataset(test_encodings, y_test)
    
    # Model
    print(f"Loading pretrained model: {model_name}")
    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=3)
    
    # Training Arguments
    # Note: On CPU, training can be slow, so we set small epochs and batch size, and check for GPU
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Training device: {device.upper()}")
    
    epochs = 3 if device == "cuda" else 2
    batch_size = 16 if device == "cuda" else 4
    
    training_args = TrainingArguments(
        output_dir="./model/bert_mindlens_checkpoints",
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_dir="./model/logs",
        logging_steps=10,
        learning_rate=2e-5,
        weight_decay=0.01,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        save_total_limit=1,
        disable_tqdm=False,
        report_to="none"
    )
    
    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        predictions = np.argmax(logits, axis=-1)
        acc = accuracy_score(labels, predictions)
        return {"accuracy": acc}
        
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=test_dataset,
        compute_metrics=compute_metrics,
    )
    
    print("Starting fine-tuning...")
    trainer.train()
    
    # Save the model
    save_path = "./model/bert_mindlens"
    print(f"Saving fine-tuned mBERT to {save_path}...")
    model.save_pretrained(save_path)
    tokenizer.save_pretrained(save_path)
    
    # Copy to backend too for API loading
    backend_save_path = "./backend/bert_mindlens"
    print(f"Saving fine-tuned mBERT to backend path: {backend_save_path}...")
    model.save_pretrained(backend_save_path)
    tokenizer.save_pretrained(backend_save_path)
    
    print("mBERT model saved successfully.")
    return model, tokenizer

def main():
    # Load dataset
    dataset_path = "data/mental_health_hinglish.csv"
    if not os.path.exists(dataset_path):
        print(f"Error: Dataset not found at {dataset_path}. Please run dataset_generation.py first.")
        sys.exit(1)
        
    df = pd.read_csv(dataset_path)
    print(f"Loaded dataset: {len(df)} samples")
    
    # Split
    df_train, df_test = train_test_split(df, test_size=0.2, random_state=42, stratify=df['label'])
    print(f"Train size: {len(df_train)}, Test size: {len(df_test)}")
    
    # Train Baseline
    train_baseline(df_train, df_test)
    
    # Train BERT
    try:
        train_bert(df_train, df_test)
    except Exception as e:
        print(f"\nWarning: Could not train/fine-tune BERT. Reason: {e}")
        print("Continuing with baseline model setup.")

if __name__ == "__main__":
    main()
