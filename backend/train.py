import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score
import joblib

# Import our preprocessing function
from utils import preprocess_text

print("Starting model training...")

# 1. Load and Prepare Data
file_path = '../data/spam.csv'
df = pd.read_csv(file_path, encoding='latin-1')
df = df.drop(['Unnamed: 2', 'Unnamed: 3', 'Unnamed: 4'], axis=1)
df.rename(columns={'v1': 'label', 'v2': 'text'}, inplace=True)
df['label'] = df['label'].map({'ham': 0, 'spam': 1})

# 2. Apply Preprocessing
print("Preprocessing text data...")
df['processed_text'] = df['text'].apply(preprocess_text)

# 3. Vectorization (TF-IDF)
vectorizer = TfidfVectorizer(max_features=3000)
X = vectorizer.fit_transform(df['processed_text']).toarray()
y = df['label'].values

# 4. Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42)

# 5. Train Model
model = MultinomialNB()
model.fit(X_train, y_train)

# 6. Evaluate Model (Quick Check)
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"Model trained with Accuracy: {accuracy * 100:.2f}%")

# 7. Save Model and Vectorizer
# joblib.dump(model, 'spam_model.joblib')
# joblib.dump(vectorizer, 'tfidf_vectorizer.joblib')

joblib.dump(model, './models/spam_model.joblib')
joblib.dump(vectorizer, './models/tfidf_vectorizer.joblib')

print("Model and vectorizer have been saved as 'spam_model.joblib' and 'tfidf_vectorizer.joblib'")
print("Training complete.")