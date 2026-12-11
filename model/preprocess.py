import re

# Dictionary mapping common Roman Hindi spelling variations to a normalized form
HINGLISH_NORMALIZATION_MAP = {
    "bohot": "bahut",
    "boht": "bahut",
    "bhaut": "bahut",
    "bahoot": "bahut",
    
    "rha": "raha",
    "rhe": "raha",
    "rhi": "raha",
    
    "nhi": "nahi",
    "ni": "nahi",
    "nahii": "nahi",
    
    "acha": "accha",
    "achha": "accha",
    "ache": "accha",
    
    "gya": "gaya",
    "gye": "gaya",
    "gyi": "gaya",
    
    "dosto": "dost",
    "friends": "dost",
    "yaar": "dost",
    
    "mai": "main",
    "mujhe": "main",
    "mera": "main",
    
    "ho workload": "workload",
    "feeling": "feel",
    "anxiety": "stress",
    "depressed": "depression",
    "suicide": "marna"
}

def clean_text(text):
    """
    Cleans Hinglish text by removing URLs, handles, emojis, and special characters,
    then lowercases and normalizes Roman Hindi words.
    """
    if not isinstance(text, str):
        return ""
    
    # 1. Lowercase
    text = text.lower()
    
    # 2. Remove URLs
    text = re.sub(r"http\s+S+|https\S+|www\.\S+|http\S+", "", text)
    
    # 3. Remove email addresses
    text = re.sub(r"\S+@\S+", "", text)
    
    # 4. Remove handles (@user)
    text = re.sub(r"@\S+", "", text)
    
    # 5. Keep only letters, numbers, and basic punctuation, remove emojis/special chars
    text = re.sub(r"[^a-zA-Z0-9\s']", " ", text)
    
    # 6. Normalize multiple spaces
    text = re.sub(r"\s+", " ", text).strip()
    
    # 7. Normalize Hinglish spelling variations
    words = text.split()
    normalized_words = []
    for word in words:
        # Check if the word is in our normalization mapping
        norm_word = HINGLISH_NORMALIZATION_MAP.get(word, word)
        normalized_words.append(norm_word)
        
    return " ".join(normalized_words)

def custom_tokenizer(text):
    """
    Custom tokenizer for Hinglish text. Cleans the text first,
    then splits into word tokens.
    """
    cleaned = clean_text(text)
    return cleaned.split()

# Quick test if run directly
if __name__ == "__main__":
    test_text = "Yaar aaj ka weather bohot mast hai! GF se jhagda ho gaya thoda, tension ho rha hai... http://example.com @user"
    print("Original:", test_text)
    print("Cleaned :", clean_text(test_text))
    print("Tokens  :", custom_tokenizer(test_text))
