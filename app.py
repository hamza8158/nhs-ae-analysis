"""
app.py
Flask web app for NHS A&E Admission Prediction
Run with: python3 app.py
Then open: http://127.0.0.1:5000
"""

from flask import Flask, render_template_string, request, jsonify
import pickle
import numpy as np
import sys
import os

sys.path.append("src")
from preprocessing import load_and_clean, get_features_and_target

app = Flask(__name__)

# ── Load model ─────────────────────────────────────────────────────────────────
with open("models/admission_model.pkl", "rb") as f:
    model = pickle.load(f)

# ── Encodings (must match preprocessing.py LabelEncoder order) ────────────────
DEPARTMENT_ENC    = {"Major A&E": 0, "Minor Injuries Unit": 1, "Single Specialty": 2, "Urgent Treatment Centre": 3}
ARRIVAL_ENC       = {"Ambulance": 0, "GP Referral": 1, "Transfer": 2, "Walk-in": 3}
COMPLAINT_ENC     = {
    "Abdominal Pain": 0, "Allergic Reaction": 1, "Back Pain": 2,
    "Breathing Difficulty": 3, "Chest Pain": 4, "Fall/Elderly": 5,
    "Fever/Infection": 6, "Fracture/Trauma": 7, "Head Injury": 8,
    "Lacerations": 9, "Mental Health Crisis": 10, "Other": 11,
    "Overdose/Poisoning": 12, "Stroke Symptoms": 13, "Urinary Tract Infection": 14,
}
HOSPITAL_SIZE_ENC = {"large": 0, "medium": 1, "small": 2}

HTML = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>NHS A&E Admission Predictor</title>
    <style>
        * { margin: 0; padding: 0; box-sizing: border-box; }

        body {
            font-family: 'Segoe UI', sans-serif;
            background: #0a0e1a;
            color: #e0e0e0;
            min-height: 100vh;
            padding: 30px 20px;
        }

        .container {
            max-width: 780px;
            margin: 0 auto;
        }

        header {
            text-align: center;
            margin-bottom: 36px;
        }

        header h1 {
            font-size: 2rem;
            color: #00d4ff;
            letter-spacing: 1px;
        }

        header p {
            color: #888;
            margin-top: 8px;
            font-size: 0.95rem;
        }

        .card {
            background: #111827;
            border: 1px solid #1e2a3a;
            border-radius: 14px;
            padding: 30px;
            margin-bottom: 24px;
        }

        .card h2 {
            font-size: 1rem;
            color: #00d4ff;
            text-transform: uppercase;
            letter-spacing: 1px;
            margin-bottom: 20px;
            border-bottom: 1px solid #1e2a3a;
            padding-bottom: 10px;
        }

        .grid {
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 18px;
        }

        .field {
            display: flex;
            flex-direction: column;
            gap: 6px;
        }

        .field.full { grid-column: span 2; }

        label {
            font-size: 0.82rem;
            color: #aaa;
            text-transform: uppercase;
            letter-spacing: 0.5px;
        }

        input, select {
            background: #0f1623;
            border: 1px solid #1e2a3a;
            border-radius: 8px;
            color: #e0e0e0;
            padding: 10px 14px;
            font-size: 0.95rem;
            width: 100%;
            transition: border-color 0.2s;
        }

        input:focus, select:focus {
            outline: none;
            border-color: #00d4ff;
        }

        button {
            width: 100%;
            padding: 14px;
            background: linear-gradient(135deg, #00d4ff, #0077ff);
            color: #000;
            font-weight: 700;
            font-size: 1rem;
            border: none;
            border-radius: 10px;
            cursor: pointer;
            letter-spacing: 0.5px;
            transition: opacity 0.2s;
            margin-top: 8px;
        }

        button:hover { opacity: 0.88; }

        #result {
            display: none;
            text-align: center;
            padding: 30px;
        }

        .result-label {
            font-size: 0.85rem;
            color: #888;
            text-transform: uppercase;
            letter-spacing: 1px;
            margin-bottom: 10px;
        }

        .result-verdict {
            font-size: 2.2rem;
            font-weight: 800;
            margin-bottom: 8px;
        }

        .admitted    { color: #ff6b6b; }
        .not-admitted { color: #00d4ff; }

        .prob-bar-wrap {
            background: #0f1623;
            border-radius: 999px;
            height: 12px;
            margin: 16px auto;
            max-width: 400px;
            overflow: hidden;
        }

        .prob-bar {
            height: 100%;
            border-radius: 999px;
            transition: width 0.6s ease;
        }

        .prob-text {
            font-size: 1rem;
            color: #ccc;
        }

        .risk-badge {
            display: inline-block;
            padding: 4px 16px;
            border-radius: 999px;
            font-size: 0.8rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 1px;
            margin-top: 12px;
        }

        .risk-high   { background: #ff6b6b22; color: #ff6b6b; border: 1px solid #ff6b6b55; }
        .risk-medium { background: #f7971e22; color: #f7971e; border: 1px solid #f7971e55; }
        .risk-low    { background: #00d4ff22; color: #00d4ff; border: 1px solid #00d4ff55; }

        .disclaimer {
            text-align: center;
            font-size: 0.78rem;
            color: #555;
            margin-top: 20px;
        }

        @media (max-width: 560px) {
            .grid { grid-template-columns: 1fr; }
            .field.full { grid-column: span 1; }
        }
    </style>
</head>
<body>
<div class="container">

    <header>
        <h1>🏥 NHS A&E Admission Predictor</h1>
        <p>Enter patient details to predict likelihood of hospital admission</p>
    </header>

    <div class="card">
        <h2>Patient Details</h2>
        <div class="grid">

            <div class="field">
                <label>Age</label>
                <input type="number" id="age" min="0" max="110" placeholder="e.g. 72" value="65">
            </div>

            <div class="field">
                <label>Triage Category</label>
                <select id="triage">
                    <option value="1">1 — Immediate (life threatening)</option>
                    <option value="2">2 — Very Urgent</option>
                    <option value="3" selected>3 — Urgent</option>
                    <option value="4">4 — Standard</option>
                    <option value="5">5 — Non-urgent</option>
                </select>
            </div>

            <div class="field">
                <label>Arrival Mode</label>
                <select id="arrival">
                    <option value="Ambulance">Ambulance</option>
                    <option value="Walk-in" selected>Walk-in</option>
                    <option value="GP Referral">GP Referral</option>
                    <option value="Transfer">Transfer</option>
                </select>
            </div>

            <div class="field">
                <label>Department</label>
                <select id="department">
                    <option value="Major A&E" selected>Major A&E</option>
                    <option value="Minor Injuries Unit">Minor Injuries Unit</option>
                    <option value="Single Specialty">Single Specialty</option>
                    <option value="Urgent Treatment Centre">Urgent Treatment Centre</option>
                </select>
            </div>

            <div class="field">
                <label>Chief Complaint</label>
                <select id="complaint">
                    <option value="Chest Pain">Chest Pain</option>
                    <option value="Abdominal Pain">Abdominal Pain</option>
                    <option value="Head Injury">Head Injury</option>
                    <option value="Fracture/Trauma">Fracture/Trauma</option>
                    <option value="Breathing Difficulty">Breathing Difficulty</option>
                    <option value="Lacerations">Lacerations</option>
                    <option value="Stroke Symptoms">Stroke Symptoms</option>
                    <option value="Overdose/Poisoning">Overdose/Poisoning</option>
                    <option value="Mental Health Crisis">Mental Health Crisis</option>
                    <option value="Urinary Tract Infection">Urinary Tract Infection</option>
                    <option value="Back Pain">Back Pain</option>
                    <option value="Fever/Infection" selected>Fever/Infection</option>
                    <option value="Fall/Elderly">Fall/Elderly</option>
                    <option value="Allergic Reaction">Allergic Reaction</option>
                    <option value="Other">Other</option>
                </select>
            </div>

            <div class="field">
                <label>Hospital Size</label>
                <select id="hospital_size">
                    <option value="large" selected>Large</option>
                    <option value="medium">Medium</option>
                    <option value="small">Small</option>
                </select>
            </div>

            <div class="field">
                <label>Wait Time (minutes)</label>
                <input type="number" id="wait_time" min="1" max="720" placeholder="e.g. 90" value="90">
            </div>

            <div class="field">
                <label>Month of Attendance</label>
                <select id="month">
                    <option value="1">January</option>
                    <option value="2">February</option>
                    <option value="3">March</option>
                    <option value="4">April</option>
                    <option value="5">May</option>
                    <option value="6">June</option>
                    <option value="7">July</option>
                    <option value="8">August</option>
                    <option value="9">September</option>
                    <option value="10">October</option>
                    <option value="11">November</option>
                    <option value="12" selected>December</option>
                </select>
            </div>

        </div>

        <button onclick="predict()">🔍 Predict Admission</button>
    </div>

    <div class="card" id="result">
        <div class="result-label">Prediction Result</div>
        <div class="result-verdict" id="verdict"></div>
        <div class="prob-bar-wrap">
            <div class="prob-bar" id="prob-bar"></div>
        </div>
        <div class="prob-text" id="prob-text"></div>
        <div id="risk-badge"></div>
    </div>

    <p class="disclaimer">
        ⚠️ This tool uses a machine learning model trained on synthetic data.
        It is for portfolio/demonstration purposes only and must not be used for real clinical decisions.
    </p>

</div>

<script>
async function predict() {
    const payload = {
        age:           parseInt(document.getElementById("age").value),
        triage:        parseInt(document.getElementById("triage").value),
        arrival:       document.getElementById("arrival").value,
        department:    document.getElementById("department").value,
        complaint:     document.getElementById("complaint").value,
        hospital_size: document.getElementById("hospital_size").value,
        wait_time:     parseInt(document.getElementById("wait_time").value),
        month:         parseInt(document.getElementById("month").value),
    };

    const res  = await fetch("/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload)
    });
    const data = await res.json();

    const resultDiv = document.getElementById("result");
    const verdict   = document.getElementById("verdict");
    const probBar   = document.getElementById("prob-bar");
    const probText  = document.getElementById("prob-text");
    const badge     = document.getElementById("risk-badge");

    resultDiv.style.display = "block";
    resultDiv.scrollIntoView({ behavior: "smooth" });

    const prob = data.admission_probability;
    const pct  = (prob * 100).toFixed(1);

    if (data.prediction === 1) {
        verdict.textContent = "⚠️ Likely to be Admitted";
        verdict.className   = "result-verdict admitted";
        probBar.style.background = "linear-gradient(90deg, #ff6b6b, #ff4444)";
    } else {
        verdict.textContent = "✅ Unlikely to be Admitted";
        verdict.className   = "result-verdict not-admitted";
        probBar.style.background = "linear-gradient(90deg, #00d4ff, #0077ff)";
    }

    probBar.style.width = pct + "%";
    probText.textContent = `Admission probability: ${pct}%`;

    let riskClass, riskLabel;
    if (prob >= 0.7)      { riskClass = "risk-high";   riskLabel = "High Risk"; }
    else if (prob >= 0.4) { riskClass = "risk-medium"; riskLabel = "Medium Risk"; }
    else                  { riskClass = "risk-low";    riskLabel = "Low Risk"; }

    badge.innerHTML = `<span class="risk-badge ${riskClass}">${riskLabel}</span>`;
}
</script>
</body>
</html>
"""

@app.route("/")
def index():
    return render_template_string(HTML)


@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()

    age        = data["age"]
    triage     = data["triage"]
    wait_time  = data["wait_time"]
    month      = data["month"]
    is_elderly = 1 if age >= 65 else 0
    high_urg   = 1 if triage <= 2 else 0
    by_amb     = 1 if data["arrival"] == "Ambulance" else 0
    long_wait  = 1 if wait_time > 120 else 0
    is_winter  = 1 if month in [12, 1, 2] else 0

    dept_enc      = DEPARTMENT_ENC.get(data["department"], 0)
    arrival_enc   = ARRIVAL_ENC.get(data["arrival"], 3)
    complaint_enc = COMPLAINT_ENC.get(data["complaint"], 11)
    size_enc      = HOSPITAL_SIZE_ENC.get(data["hospital_size"], 0)

    features = np.array([[
        age, triage, wait_time, month,
        is_elderly, 0, is_winter,
        high_urg, by_amb, long_wait,
        dept_enc, arrival_enc, complaint_enc, size_enc
    ]])

    prediction = int(model.predict(features)[0])
    probability = float(model.predict_proba(features)[0][1])

    return jsonify({
        "prediction": prediction,
        "admission_probability": round(probability, 4)
    })


if __name__ == "__main__":
    print("🏥 NHS A&E Admission Predictor running at http://127.0.0.1:5000")
    app.run(debug=True)