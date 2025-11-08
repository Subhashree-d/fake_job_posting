import os
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score
import pickle


BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # project root
DATA_PATH = os.path.join(BASE_DIR, 'data', 'fake_job_postings.csv')
MODEL_DIR = os.path.join(BASE_DIR, 'model')
os.makedirs(MODEL_DIR, exist_ok=True)


df = pd.read_csv(DATA_PATH)
df = df[['title', 'location', 'description', 'company_profile', 'fraudulent']]
df.dropna(subset=['description'], inplace=True)


df['text'] = (
    df['title'].fillna('') + ' ' +
    df['location'].fillna('') + ' ' +
    df['description'].fillna('') + ' ' +
    df['company_profile'].fillna('')
)


X_train, X_test, y_train, y_test = train_test_split(
    df['text'], df['fraudulent'], test_size=0.2, random_state=42
)


tfidf = TfidfVectorizer(stop_words='english', max_features=5000)
X_train_tfidf = tfidf.fit_transform(X_train)
X_test_tfidf = tfidf.transform(X_test)

model = LogisticRegression(max_iter=300)
model.fit(X_train_tfidf, y_train)


y_pred = model.predict(X_test_tfidf)
print("✅ Accuracy:", accuracy_score(y_test, y_pred))
print("\n📊 Classification Report:\n", classification_report(y_test, y_pred))


pickle.dump(model, open(os.path.join(MODEL_DIR, 'fake_job_model.pkl'), 'wb'))
pickle.dump(tfidf, open(os.path.join(MODEL_DIR, 'tfidf_vectorizer.pkl'), 'wb'))

print(f"\n Model and TF-IDF Vectorizer saved successfully in: {MODEL_DIR}")
