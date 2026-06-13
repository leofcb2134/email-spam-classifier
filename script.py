import pandas as pd

df = pd.read_csv("spam (1).csv" , encoding = "ISO-8859-1")

df.columns = ["label","message","c1","c2","c3"]

df = df[["label","message","c1","c2","c3"]]

df = df[["label","message"]]

print(df.head())
print(df.shape)
print(df["label"].value_counts())

import re
from nltk.corpus import stopwords
import nltk
nltk.download('stopwords')
nltk.download('punkt_tab')

def clean_text(text):

    text = text.lower()
    text = re.sub(r'[^a-zA-Z\s]','',text)
    stop_words = set(stopwords.words('english'))
    words = text.split()
    words = [w for w in words if w not in stop_words]
    return' '.join(words)

df['cleaned'] = df['message'].apply(clean_text)

print(df[['message','cleaned']].head())

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split

X = df['cleaned']
Y = df['label']

X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size = 0.2, random_state = 42)

vectorizer = TfidfVectorizer()
X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

print("Training data shape:",X_train_tfidf.shape)
print("Testing data shape:",X_test_tfidf.shape)

from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score,classification_report

model = MultinomialNB()
model.fit(X_train_tfidf,Y_train)

Y_pred = model.predict(X_test_tfidf)

print("Accuracy:",accuracy_score(Y_test,Y_pred))
print(classification_report(Y_test,Y_pred))

import pickle

with open('spam_model.pkl','wb') as f:
    pickle.dump(model,f)

with open('vectorizer.pkl','wb') as f:
    pickle.dump(vectorizer,f)

print("Model saved Successfully!")









