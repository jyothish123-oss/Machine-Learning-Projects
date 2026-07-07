import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB

from sklearn.metrics import accuracy_score, classification_report

# Load Dataset
data = pd.read_csv(
    "SMSSpamCollection",
    sep="\t",
    header=None,
    names=["label", "message"]
)

# Keep only required columns
data = data[['label','message']]

# Convert labels
data['label'] = data['label'].map({
    'ham':0,
    'spam':1
})

X = data['message']
y = data['label']

# Train Test Split
X_train,X_test,y_train,y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# TF-IDF
vectorizer = TfidfVectorizer(stop_words='english')

X_train = vectorizer.fit_transform(X_train)
X_test = vectorizer.transform(X_test)

# Train
model = MultinomialNB()

model.fit(X_train,y_train)

# Prediction
y_pred = model.predict(X_test)

print("Accuracy:",accuracy_score(y_test,y_pred))

print(classification_report(y_test,y_pred))

# Test your own message
msg = input("Enter Message: ")

msg = vectorizer.transform([msg])

prediction = model.predict(msg)

if prediction[0]==1:
    print("Spam Mail")
else:
    print("Ham Mail")