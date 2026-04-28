import re
import pandas as pd

STOPWORDS = {
    "i", "me", "my", "we", "our", "you", "your", "he", "him", "she",
    "her", "it", "its", "they", "them", "what", "this", "that", "these",
    "those", "am", "is", "are", "was", "were", "be", "been", "have",
    "has", "had", "do", "does", "did", "a", "an", "the", "and", "but",
    "if", "or", "as", "at", "by", "for", "with", "of", "to", "in",
    "on", "from", "so", "will", "just", "can", "could", "would",
    "should", "very", "also", "more", "than", "then", "no", "not",
}

def clean_text(text):
    if not isinstance(text, str):
        return ""
    text = text.lower()                            # lowercase
    text = re.sub(r"http\S+|www\S+", "", text)     # remove URLs
    text = re.sub(r"<.*?>", "", text)              # remove HTML tags
    text = re.sub(r"@\w+|#\w+", "", text)          # remove mentions/hashtags
    text = re.sub(r"[^a-z\s]", "", text)           # remove punctuation
    text = re.sub(r"\s+", " ", text).strip()       # remove extra spaces
    tokens = [w for w in text.split() if w not in STOPWORDS and len(w) > 1]
    return " ".join(tokens)

def preprocess_dataframe(df):
    df = df.copy()
    df["cleaned_text"] = df["text"].apply(clean_text)
    df = df[df["cleaned_text"].str.strip() != ""].reset_index(drop=True)
    print(f"Preprocessing done. {len(df)} rows ready.")
    return df

if __name__ == "__main__":
    # Quick test
    samples = [
        "This product is AMAZING!!! https://example.com #love @brand",
        "Terrible experience. Worst ever!!",
        "It's okay. Nothing special.",
    ]
    for s in samples:
        print(f"Original : {s}")
        print(f"Cleaned  : {clean_text(s)}")
        print()