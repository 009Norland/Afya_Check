from flask import Flask, render_template, request, jsonify
from dotenv import load_dotenv
from groq import Groq
import pickle
import json
import numpy as np
import pandas as pd
import os
import re

load_dotenv()

# groq client
groq_client = Groq(api_key=os.environ.get("GROQ_API_KEY"))

app = Flask(__name__)

with open("model/symptom_model.pkl", "rb") as f:
    model = pickle.load(f)

with open("model/label_encoder.pkl", "rb") as f:
    le = pickle.load(f)

with open("model/symptoms.json", "r") as f:
    symptoms = json.load(f)

with open("model/risk_map.json", "r") as f:
    risk_map = json.load(f)

with open("model/action_map.json", "r") as f:
    action_map = json.load(f)

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/extract_symptoms", methods=["POST"])
def extract_symptoms():
    try:
        data      = request.get_json()
        user_text = data.get("text", "").strip()

        if not user_text:
            return jsonify({"error": "No text provided"}), 400

        prompt = f"""You are a medical symptom extraction assistant.

The user has described how they feel in their own words. Your job is to map what they said to symptoms from the list below.

USER DESCRIPTION:
"{user_text}"

KNOWN SYMPTOMS LIST:
{json.dumps(symptoms, indent=2)}

Instructions:
- Read the user description carefully
- Match any symptoms they mention (directly or indirectly) to items in the known symptoms list
- For example "my body is hot" means high_fever or mild_fever
- "I keep throwing up" means vomiting
- "my joints hurt" means joint_pain
- Be generous — if something roughly matches, include it
- Return ONLY a JSON object with this exact format, nothing else:
{{"matched_symptoms": ["symptom_1", "symptom_2"], "interpretation": "Brief human-readable summary of what was detected"}}"""

        response = groq_client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[{"role": "user", "content": prompt}],
            max_tokens=500
        )
        raw = response.choices[0].message.content.strip()
        raw = raw.replace("```json", "").replace("```", "").strip()

        json_match = re.search(r'\{.*\}', raw, re.DOTALL)
        if not json_match:
            return jsonify({"error": "Could not parse symptoms"}), 500

        result  = json.loads(json_match.group())
        matched = [s for s in result.get("matched_symptoms", []) if s in symptoms]

        return jsonify({
            "matched_symptoms": matched,
            "interpretation":   result.get("interpretation", ""),
            "count":            len(matched)
        })

    except Exception as e:
        print("ERROR:", str(e))
        import traceback
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500


@app.route("/predict", methods=["POST"])
def predict():
    data     = request.get_json()
    selected = data.get("symptoms", [])

    if not selected:
        return jsonify({"error": "No symptoms provided"}), 400

    input_df   = pd.DataFrame([[1 if s in selected else 0 for s in symptoms]], columns=symptoms)
    pred_enc   = model.predict(input_df)[0]
    pred_proba = model.predict_proba(input_df)[0]
    disease    = le.inverse_transform([pred_enc])[0]
    confidence = round(float(np.max(pred_proba)) * 100, 1)
    risk       = risk_map.get(disease, "Medium")
    action     = action_map.get(risk, "")

    top3_idx     = np.argsort(pred_proba)[::-1][:3]
    alternatives = [
        {
            "disease":    le.inverse_transform([i])[0],
            "confidence": round(float(pred_proba[i]) * 100, 1)
        }
        for i in top3_idx
    ]

    return jsonify({
        "disease":       disease,
        "confidence":    confidence,
        "risk":          risk,
        "action":        action,
        "alternatives":  alternatives,
        "symptoms_used": selected
    })


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)