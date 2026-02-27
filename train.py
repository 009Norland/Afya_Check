import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import cross_val_score
from sklearn.metrics import accuracy_score
import pickle
import json
import os

train = pd.read_csv("data/Training.csv")
test  = pd.read_csv("data/Testing.csv")

train.columns = train.columns.str.strip()
test.columns  = test.columns.str.strip()

train = train.loc[:, ~train.columns.str.contains("^Unnamed")]
test  = test.loc[:,  ~test.columns.str.contains("^Unnamed")]

X_train = train.drop("prognosis", axis=1)
y_train = train["prognosis"]
X_test  = test.drop("prognosis", axis=1)
y_test  = test["prognosis"]

le = LabelEncoder()
y_train_enc = le.fit_transform(y_train)
y_test_enc  = le.transform(y_test)

symptoms = list(X_train.columns)

print("Training model...")
model = RandomForestClassifier(
    n_estimators=200,
    max_depth=15,
    random_state=42,
    class_weight="balanced"
)
model.fit(X_train, y_train_enc)

train_acc = accuracy_score(y_train_enc, model.predict(X_train))
test_acc  = accuracy_score(y_test_enc,  model.predict(X_test))
cv_scores = cross_val_score(model, X_train, y_train_enc, cv=5)

print(f"Train accuracy : {train_acc*100:.2f}%")
print(f"Test accuracy  : {test_acc*100:.2f}%")
print(f"CV accuracy    : {cv_scores.mean()*100:.2f}% (+/- {cv_scores.std()*100:.2f}%)")

risk_map = {
    "Fungal infection": "Low", "Allergy": "Low", "GERD": "Low",
    "Chronic cholestasis": "Medium", "Drug Reaction": "Medium",
    "Peptic ulcer diseae": "Low", "AIDS": "High", "Diabetes": "Medium",
    "Gastroenteritis": "Low", "Bronchial Asthma": "Medium",
    "Hypertension": "Medium", "Migraine": "Low", "Cervical spondylosis": "Low",
    "Paralysis (brain hemorrhage)": "High", "Jaundice": "Medium",
    "Malaria": "High", "Chicken pox": "Low", "Dengue": "High",
    "Typhoid": "High", "hepatitis A": "Medium", "Hepatitis B": "High",
    "Hepatitis C": "High", "Hepatitis D": "High", "Hepatitis E": "Medium",
    "Alcoholic hepatitis": "Medium", "Tuberculosis": "High",
    "Common Cold": "Low", "Pneumonia": "High", "Dimorphic hemmorhoids(piles)": "Low",
    "Heart attack": "High", "Varicose veins": "Low", "Hypothyroidism": "Medium",
    "Hyperthyroidism": "Medium", "Hypoglycemia": "Medium", "Osteoarthritis": "Low",
    "Arthritis": "Low", "(vertigo) Paroxymal Positional Vertigo": "Low",
    "Acne": "Low", "Urinary tract infection": "Medium", "Psoriasis": "Low",
    "Impetigo": "Low"
}

action_map = {
    "Low":    "Rest at home, stay hydrated and monitor symptoms. Visit a clinic if symptoms worsen.",
    "Medium": "Visit a clinic or health center within 24 hours for proper diagnosis and treatment.",
    "High":   "Seek medical attention immediately. Go to the nearest hospital or emergency room."
}

# Save everything
os.makedirs("model", exist_ok=True)

with open("model/symptom_model.pkl", "wb") as f:
    pickle.dump(model, f)

with open("model/label_encoder.pkl", "wb") as f:
    pickle.dump(le, f)

with open("model/symptoms.json", "w") as f:
    json.dump(symptoms, f)

with open("model/risk_map.json", "w") as f:
    json.dump(risk_map, f)

with open("model/action_map.json", "w") as f:
    json.dump(action_map, f)

print("\nModel saved successfully!")
print(f"Total symptoms: {len(symptoms)}")
print(f"Total diseases: {len(le.classes_)}")
print("\nDiseases the model can detect:")
for d in sorted(le.classes_):
    risk = risk_map.get(d, "Medium")
    print(f"  {d} [{risk}]")
