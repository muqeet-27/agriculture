import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import accuracy_score, classification_report
import pickle
import os

# Load and preprocess data
fertilizer_df = pd.read_csv('Fertilizer Prediction.csv')

# Clean column names
fertilizer_df.columns = [c.strip().replace(' ', '_').replace(',', '') for c in fertilizer_df.columns]

# Encode categorical features
le_soil = LabelEncoder()
le_crop = LabelEncoder()
le_fert = LabelEncoder()
fertilizer_df['Soil_Type_enc'] = le_soil.fit_transform(fertilizer_df['Soil_Type'])
fertilizer_df['Crop_Type_enc'] = le_crop.fit_transform(fertilizer_df['Crop_Type'])
fertilizer_df['Fertilizer_Name_enc'] = le_fert.fit_transform(fertilizer_df['Fertilizer_Name'])

# Features and target
feature_cols = ['Temparature', 'Humidity', 'Moisture', 'Soil_Type_enc', 'Crop_Type_enc', 'Nitrogen', 'Potassium', 'Phosphorous']
X = fertilizer_df[feature_cols]
y = fertilizer_df['Fertilizer_Name_enc']

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Train Random Forest Classifier
rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_train_scaled, y_train)

# Evaluate
y_pred = rf.predict(X_test_scaled)
acc = accuracy_score(y_test, y_pred)
print(f"Fertilizer Recommendation Model Accuracy: {acc:.2f}")
print(classification_report(y_test, y_pred, target_names=le_fert.classes_))

# Save model and encoders
if not os.path.exists('models'):
    os.makedirs('models')
with open('models/fertilizer_model.pkl', 'wb') as f:
    pickle.dump(rf, f)
with open('models/fertilizer_scaler.pkl', 'wb') as f:
    pickle.dump(scaler, f)
with open('models/fertilizer_encoders.pkl', 'wb') as f:
    pickle.dump({'soil': le_soil, 'crop': le_crop, 'fertilizer': le_fert}, f)
with open('models/fertilizer_features.pkl', 'wb') as f:
    pickle.dump(feature_cols, f)
print("Fertilizer model and encoders saved in 'models' directory.")