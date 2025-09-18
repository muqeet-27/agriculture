import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.metrics import classification_report
import joblib

# =====================
# Load Data
# =====================
df = pd.read_csv("pesticide_data_cleaned.csv")

# Clean Pest Name
df["Pest Name"] = df["Pest Name"].str.strip().str.title()

# Split pesticide list into multiple labels
df["Most Commonly Used Pesticides"] = df["Most Commonly Used Pesticides"].apply(
    lambda x: [p.strip().title() for p in x.split(",")]
)

# =====================
# Features & Labels
# =====================
X = df["Pest Name"]
y = df["Most Commonly Used Pesticides"]

# MultiLabel encoding
mlb = MultiLabelBinarizer()
Y = mlb.fit_transform(y)

# =====================
# Train/Test Split
# =====================
X_train, X_test, y_train, y_test = train_test_split(X, Y, test_size=0.2, random_state=42)

# =====================
# Vectorization
# =====================
vectorizer = TfidfVectorizer()
X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

# =====================
# Model Training (OneVsRest for Multi-Label)
# =====================
base_model = LogisticRegression(max_iter=2000)
model = OneVsRestClassifier(base_model)
model.fit(X_train_tfidf, y_train)

# =====================
# Evaluation
# =====================
y_pred = model.predict(X_test_tfidf)
print("Classification Report:")
print(classification_report(y_test, y_pred, target_names=mlb.classes_))

# =====================
# Save Model & Encoders
# =====================
import os
# Save models in 'models' folder
if not os.path.exists('models'):
    os.makedirs('models')
joblib.dump(model, os.path.join('models', "pest_pesticide_model.pkl"))
joblib.dump(vectorizer, os.path.join('models', "tfidf_vectorizer.pkl"))
joblib.dump(mlb, os.path.join('models', "label_binarizer.pkl"))
print("✅ Multi-label model saved successfully in 'models' folder!")
