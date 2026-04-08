import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import BernoulliNB
from sklearn.metrics import classification_report, confusion_matrix

# Load the dataset
data = pd.read_json("Sarcasm.json", lines=True)
data = data[["headline", "is_sarcastic"]]
data["is_sarcastic"] = data["is_sarcastic"].map({0:"Not Sarcasm",1:"Sarcasm"})

cv = CountVectorizer(stop_words="english")
X = cv.fit_transform(data["headline"])
y = data["is_sarcastic"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)

model = BernoulliNB()
model.fit(X_train, y_train)

pred = model.predict(X_test)
print(classification_report(y_test, pred))

def predict_sarcasm(text):
    vec = cv.transform([text])
    return model.predict(vec)[0]