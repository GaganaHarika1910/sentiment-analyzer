# preprocess.py
import re
import string
import pandas as pd
import nltk
import contractions
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk import word_tokenize, pos_tag
from sklearn.model_selection import train_test_split

# Ensure required NLTK data is available
nltk.download('punkt')
nltk.download('stopwords')
nltk.download('wordnet')
nltk.download('omw-1.4')
nltk.download('averaged_perceptron_tagger')

# ---------- Helper functions ----------

def strip_urls_mentions(text):
    """Remove URLs and Twitter @mentions and HTML entities."""
    text = re.sub(r'http\S+|www\.\S+', ' ', text)        # remove urls
    text = re.sub(r'@\w+', ' ', text)                   # remove mentions
    text = re.sub(r'&amp;', 'and', text)                # HTML entity
    return text

def remove_rt(text):
    """Remove RT token (retweet) common in Twitter data."""
    return re.sub(r'\brt\b', ' ', text, flags=re.IGNORECASE)

def remove_hashtag_symbol(text):
    """Remove only the '#' symbol but keep the word (e.g., #happy -> happy)."""
    return re.sub(r'#', '', text)

def remove_non_alphanum(text):
    """Remove characters other than letters and numbers (keeps spaces)."""
    return re.sub(r'[^A-Za-z0-9\s]', ' ', text)

def expand_contractions(text):
    """Expand contractions using the contractions lib."""
    return contractions.fix(text)

# Map NLTK POS tags to WordNet POS for lemmatization
from nltk.corpus.reader.wordnet import NOUN, VERB, ADJ, ADV
def get_wordnet_pos(treebank_tag):
    if treebank_tag.startswith('J'):
        return ADJ
    elif treebank_tag.startswith('V'):
        return VERB
    elif treebank_tag.startswith('N'):
        return NOUN
    elif treebank_tag.startswith('R'):
        return ADV
    else:
        return NOUN  # default

lemmatizer = WordNetLemmatizer()
STOPWORDS = set(stopwords.words('english'))

def tokenize_clean_lemmatize(text, remove_stopwords=True):
    """Tokenize, optional stopword removal, and lemmatization with POS tagging."""
    tokens = word_tokenize(text)
    if remove_stopwords:
        tokens = [t for t in tokens if t.lower() not in STOPWORDS]
    # POS tag and lemmatize
    pos_tags = pos_tag(tokens)
    lemmas = []
    for token, pos in pos_tags:
        wn_pos = get_wordnet_pos(pos)
        lemma = lemmatizer.lemmatize(token, pos=wn_pos)
        lemmas.append(lemma.lower())
    return ' '.join(lemmas)

# ---------- Master preprocess function ----------

def preprocess_text(text, for_transformer=False):
    """
    text: raw tweet string
    for_transformer: if True -> less aggressive cleaning (keep punctuation/casing minimally)
    returns: cleaned string
    """
    if not isinstance(text, str):
        return ''

    # 1) Basic cleanup
    s = text.strip()
    s = strip_urls_mentions(s)
    s = remove_rt(s)
    s = s.replace('\n', ' ').replace('\r', ' ')
    s = remove_hashtag_symbol(s)   # keep word but drop '#'
    s = expand_contractions(s)     # "don't" -> "do not"

    if for_transformer:
        # Minimal cleaning required for transformer models:
        # - remove extra whitespace, keep punctuation (transformers handle tokens)
        s = re.sub(r'\s+', ' ', s).strip()
        return s

    # For classical ML: more aggressive cleaning
    s = s.lower()
    s = remove_non_alphanum(s)            # remove punctuation
    s = re.sub(r'\d+', ' ', s)            # optionally remove numbers
    s = re.sub(r'\s+', ' ', s).strip()    # normalize whitespace
    s = tokenize_clean_lemmatize(s, remove_stopwords=True)
    return s

# ---------- Main flow ----------

def main():
    # adjust filename to your CSV, exact filename present in your folder
    infile = "sentiment_emotions.csv"    # <- update if your filename differs
    df = pd.read_csv(infile, encoding='utf-8', low_memory=False)

    print("Original shape:", df.shape)
    # Inspect column names to find text & sentiment column names:
    print("Columns:", df.columns.tolist())

    # If your text column is named differently (e.g., 'text' or 'tweet'), change below accordingly
    TEXT_COL = 'Text'        # change to actual column name if needed
    SENT_COL = 'sentiment'   # change to actual column name if needed

    # Quick safety: if columns not found, try common alternatives
    if TEXT_COL not in df.columns:
        # print sample to help you identify column
        print("Sample columns and first row to help identify text column:")
        print(df.head(1).T)
        raise SystemExit(f"Could not find column {TEXT_COL} - update TEXT_COL in script.")

    # Keep only needed columns
    df = df[[TEXT_COL, SENT_COL]].copy()

    # Drop nulls / duplicates
    df.dropna(subset=[TEXT_COL], inplace=True)
    df.drop_duplicates(subset=[TEXT_COL], inplace=True)
    print("After dropping nulls/dupes:", df.shape)

    # Apply cleaning: set for_transformer=True if you plan to use a transformer
    print("Cleaning text (this may take a while)...")
    df['text_clean'] = df[TEXT_COL].apply(preprocess_text, args=(False,))  # False -> classical cleaning

    # If you want also a transformer version, create it:
    df['text_transformer'] = df[TEXT_COL].apply(preprocess_text, args=(True,))

    # Quick sanity checks
    print("Sample cleaned text:")
    print(df[['text_clean', 'text_transformer']].head(5))

    # Save cleaned CSV
    out_clean = "cleaned_tweets.csv"
    df.to_csv(out_clean, index=False)
    print(f"Saved cleaned dataset to {out_clean}")

    # Optional: label encoding (map sentiments to numeric labels)
    label_map = { 'positive': 1, 'negative': 0, 'neutral': 2 }
    if not pd.api.types.is_numeric_dtype(df[SENT_COL]):
        df['label'] = df[SENT_COL].map(label_map)
    else:
        df['label'] = df[SENT_COL].astype(int)

    # Train/test split
    train_df, test_df = train_test_split(df, test_size=0.2, random_state=42, stratify=df['label'])
    train_df.to_csv("train.csv", index=False)
    test_df.to_csv("test.csv", index=False)
    print("Saved train.csv and test.csv")
    print("Train shape:", train_df.shape, "Test shape:", test_df.shape)

if __name__ == "__main__":
    main()
