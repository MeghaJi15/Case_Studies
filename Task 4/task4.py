import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

from sklearn.metrics import accuracy_score

df = pd.read_csv("spam.csv", encoding="latin-1")

# keep only useful columns
df = df[['v1','v2']]

# rename columns
df.columns = ['label','message']

print(df.head())
df['label'] = df['label'].map({'ham':0, 'spam':1})
X = df['message']
y = df['label']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

vectorizer = CountVectorizer()

X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

model = MultinomialNB()

model.fit(X_train_vec, y_train)

predictions = model.predict(X_test_vec)

accuracy = accuracy_score(y_test, predictions)

print("Accuracy:", accuracy)

msg = ["Congratulations! You won a free lottery ticket"]

msg_vec = vectorizer.transform(msg)

result = model.predict(msg_vec)

if result[0] == 1:
    print("Spam Message")
else:
    print("Not Spam")

    