import pandas as pd
import urllib.request

url = "https://raw.githubusercontent.com/justmarkham/pycon-2016-tutorial/master/data/sms.tsv"
file_path = "sms.tsv"

urllib.request.urlretrieve(url, file_path)

df = pd.read_csv("sms.tsv", sep="\t", header=None, names=["label", "message"])

df['label'] = df['label'].map({'ham': 0, 'spam': 1})
df.head()

from sklearn.model_selection import train_test_split

X = df['message']
y = df['label']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

from sklearn.feature_extraction.text import CountVectorizer

vectorizer = CountVectorizer(stop_words='english')

X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

from sklearn.naive_bayes import MultinomialNB

model = MultinomialNB()
model.fit(X_train_vec, y_train)

from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

y_pred = model.predict(X_test_vec)

print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))

def predict_sms(text):
    vec = vectorizer.transform([text])
    return "Spam" if model.predict(vec)[0] == 1 else "Ham"

predict_sms("You won $1000 cash! Click here to claim now")