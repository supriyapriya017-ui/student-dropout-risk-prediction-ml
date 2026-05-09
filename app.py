from flask import Flask, render_template, request
import joblib
import numpy as np
import matplotlib.pyplot as plt
import os

app = Flask(__name__)

# Load model + scaler
model = joblib.load("model.pkl")
scaler = joblib.load("scaler.pkl")


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    try:
        # Get input values
        features = [
            int(request.form["marital_status"]),
            int(request.form["application_mode"]),
            int(request.form["course"]),
            int(request.form["attendance"]),
            int(request.form["previous_qualification"]),
            int(request.form["educational_special_needs"]),
            int(request.form["debtor"]),
            int(request.form["tuition_fees"]),
            int(request.form["scholarship_holder"])
        ]

        # Convert to numpy
        features = np.array(features).reshape(1, -1)

        # Apply scaler ONLY (no poly for RF)
        features = scaler.transform(features)

        print("INPUT FEATURES:", features)

        # Prediction
        prediction = model.predict(features)[0]

        # Probability
        if hasattr(model, "predict_proba"):
            proba = model.predict_proba(features)[0]
        else:
            proba = [0.5, 0.5]

        # Handle probabilities
        if len(proba) == 2:
            dropout_pct  = round(float(proba[0]) * 100, 1)
            enrolled_pct = 0
            graduate_pct = round(float(proba[1]) * 100, 1)
        else:
            dropout_pct  = round(float(proba[0]) * 100, 1)
            enrolled_pct = round(float(proba[1]) * 100, 1)
            graduate_pct = round(float(proba[2]) * 100, 1)

        # ✅ ALWAYS define confidence
        confidence = round(float(max(proba)) * 100, 1)

        # Result label (binary model)
        if int(prediction) == 0:
            result = "Dropout"
        else:
            result = "Graduate"

        print(f"DEBUG => prediction: {result}, confidence: {confidence}%")

        return render_template("result.html",
                               prediction=result,
                               confidence=confidence,
                               dropout_pct=dropout_pct,
                               enrolled_pct=enrolled_pct,
                               graduate_pct=graduate_pct)

    except Exception as e:
        return f"Error occurred: {str(e)}"


if __name__ == "__main__":
    app.run(debug=True)