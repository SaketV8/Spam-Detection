import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
import string
import os


# Ensure NLTK data is available
def download_nltk_data():
    try:
        nltk.data.find('corpora/stopwords')
    except LookupError:
        print("Downloading NLTK stopwords...")
        nltk.download('stopwords')
    try:
        nltk.data.find('tokenizers/punkt')
    except LookupError:
        print("Downloading NLTK punkt...")
        nltk.download('punkt')


# Call this once on import
download_nltk_data()

ps = PorterStemmer()
stop_words = set(stopwords.words('english'))


def preprocess_text(text):
    """
    Cleans and preprocesses text:
    1. Lowercase
    2. Tokenize
    3. Remove punctuation/non-alphanumeric
    4. Remove stop words
    5. Stem
    """
    text = text.lower()
    words = nltk.word_tokenize(text)

    processed_words = []
    for word in words:
        if word.isalnum():
            if word not in stop_words:
                processed_words.append(ps.stem(word))

    return " ".join(processed_words)