
import pandas as pd
import re
import nltk

from nltk.corpus import stopwords
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, classification_report

# Download stopwords
nltk.download('stopwords', quiet=True)

stop_words = set(stopwords.words('english'))

# 1. Load dataset
data = pd.read_csv("dataset.csv")

# 2. Text preprocessing
def preprocess_text(text):
    text = text.lower()

    # Remove URLs
    text = re.sub(r'http\S+|www\S+', '', text)

    # Remove special characters and numbers
    text = re.sub(r'[^a-z\s]', '', text)

    # Tokenization
    words = text.split()

    # Remove stopwords
    words = [word for word in words if word not in stop_words]

    return " ".join(words)


data['text'] = data['text'].apply(preprocess_text)

# 3. Separate features and labels
X = data['text']
y = data['sentiment']

# 4. Convert text into numerical features using TF-IDF
vectorizer = TfidfVectorizer()
X_features = vectorizer.fit_transform(X)

# 5. Split dataset into training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    X_features,
    y,
    test_size=0.25,
    random_state=42,
    stratify=y
)

# 6. Train Logistic Regression classifier
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# 7. Evaluate the model
y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred, average='weighted')

print("\n----- MODEL EVALUATION -----")
print("Accuracy:", round(accuracy * 100, 2), "%")
print("F1 Score:", round(f1, 2))

print("\nClassification Report:")
print(classification_report(y_test, y_pred, zero_division=0))

# 8. CLI for sentiment prediction
print("\n===== SENTIMENT ANALYSIS TOOL =====")
print("Enter 'exit' to stop.")

while True:
    user_text = input("\nEnter your text: ")

    if user_text.lower() == 'exit':
        print("Thank you for using Sentiment Analysis Tool!")
        break

    cleaned_text = preprocess_text(user_text)

    # Convert input text into numerical features
    text_features = vectorizer.transform([cleaned_text])

    # Predict sentiment
    prediction = model.predict(text_features)

    print("Predicted Sentiment:", prediction[0].upper())
