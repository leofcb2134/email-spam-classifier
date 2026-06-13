import pickle

with open('spam_model.pkl','rb') as f:
    model = pickle.load(f)

with open('vectorizer.pkl','rb') as f:
    vectorizer = pickle.load(f)

messages = [
    "Win free prize money now click here",
    "Hey can we meet tomorrow for lunch",
    "Congratulations you won 1000 rupees claim now",
    "Are you coming to class today?"
]

for msg in messages:
    msg_tfidf = vectorizer.transform([msg])
    prediction = model.predict(msg_tfidf)
    print(f"Message: {msg[:40]}...-> {prediction[0].upper()}")