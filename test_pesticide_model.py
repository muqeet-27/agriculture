import joblib
import os
import numpy as np

# Load trained models and encoders
model = joblib.load(os.path.join('models', 'pest_pesticide_model.pkl'))
vectorizer = joblib.load(os.path.join('models', 'tfidf_vectorizer.pkl'))
mlb = joblib.load(os.path.join('models', 'label_binarizer.pkl'))

def recommend_pesticides(pest_name, threshold=0.3):
    pest_name_clean = pest_name.strip().title()
    pest_vec = vectorizer.transform([pest_name_clean])
    # Get probabilities for each label
    probs = model.predict_proba(pest_vec)
    # Apply threshold to get all relevant pesticides
    pred_labels = (probs[0] >= threshold).astype(int)
    pred_labels = np.array([pred_labels])  # Ensure correct shape for inverse_transform
    pesticides = mlb.inverse_transform(pred_labels)
    return pesticides[0] if pesticides else []

if __name__ == "__main__":
    print("=== Pesticide Recommendation System ===")
    while True:
        pest = input("Enter pest name (or 'exit' to quit): ").strip()
        if pest.lower() == 'exit':
            break
        result = recommend_pesticides(pest)
        if result:
            print(f"Recommended pesticides for '{pest}': {', '.join(result)}")
        else:
            print(f"No recommendation found for '{pest}'.")
import joblib
import os
import numpy as np

# Load trained models and encoders
model = joblib.load(os.path.join('models', 'pest_pesticide_model.pkl'))
vectorizer = joblib.load(os.path.join('models', 'tfidf_vectorizer.pkl'))
mlb = joblib.load(os.path.join('models', 'label_binarizer.pkl'))

def recommend_pesticides(pest_name):
    # Preprocess pest name
    pest_name_clean = pest_name.strip().title()
    # Vectorize
    pest_vec = vectorizer.transform([pest_name_clean])
    # Predict
    pred = model.predict(pest_vec)
    # Get pesticide labels
    pesticides = mlb.inverse_transform(pred)
    # Return as list
    return pesticides[0] if pesticides else []

if __name__ == "__main__":
    print("=== Pesticide Recommendation System ===")
    while True:
        pest = input("Enter pest name (or 'exit' to quit): ").strip()
        if pest.lower() == 'exit':
            break
        result = recommend_pesticides(pest)
        if result:
            print(f"Recommended pesticides for '{pest}': {', '.join(result)}")
        else:
            print(f"No recommendation found for '{pest}'.")
