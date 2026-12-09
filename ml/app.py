
"""Python ML API for Smart Diabetes Prediction."""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap

from flask import Flask, jsonify, request
from flask_cors import CORS


# --------------------------------------------------
# APP CONFIGURATION
# --------------------------------------------------

app = Flask(__name__)

# Allow requests from the Express backend during development.
CORS(app)

ROOT = Path(__file__).resolve().parent

bundle = joblib.load(ROOT / "diabetes_model.joblib")

model = bundle["model"]
NUMERIC = bundle["numeric"]
CATEGORICAL = bundle["categorical"]
FEATURES = bundle["features"]


OPTIONS = {
    "Gender": ["Male", "Female"],
    "Diet_Type": ["Healthy", "Moderate", "Unhealthy"],
    "Exercise_Frequency": [
        "Daily",
        "3-5 times/week",
        "1-2 times/week",
        "Rarely"
    ],
    "Heredity": ["Yes", "No"],
    "Smoking": ["Yes", "No"],
    "Alcohol": ["Low", "Moderate", "High"]
}


# --------------------------------------------------
# SHAP EXPLAINABILITY
# --------------------------------------------------

preprocessor = model.named_steps["preprocessing"]
classifier = model.named_steps["classifier"]

SHAP_FEATURES = preprocessor.get_feature_names_out()

explainer = shap.LinearExplainer(
    classifier,
    np.zeros((1, len(SHAP_FEATURES)))
)


def explain_prediction(values):

    patient = pd.DataFrame([values], columns=FEATURES)

    transformed = preprocessor.transform(patient)

    if hasattr(transformed, "toarray"):
        transformed = transformed.toarray()

    shap_values = np.asarray(
        explainer(transformed).values
    )

    # Handle SHAP output dimensions across versions.
    if shap_values.ndim == 3:
        shap_values = shap_values[0, :, 1]
    elif shap_values.ndim == 2:
        shap_values = shap_values[0]

    contributions = []

    for name, value in zip(SHAP_FEATURES, shap_values):

        readable_name = (
            name.replace("numeric__", "")
                .replace("categorical__", "")
                .replace("_", " ")
        )

        contributions.append({
            "name": readable_name,
            "value": round(float(value), 3),
            "direction": "Higher" if value > 0 else "Lower",
            "strength": abs(float(value))
        })

    contributions.sort(
        key=lambda item: item["strength"],
        reverse=True
    )

    top = contributions[:5]

    maximum = max(
        (item["strength"] for item in top),
        default=0
    )

    for item in top:
        item["width"] = (
            round(item["strength"] / maximum * 100, 1)
            if maximum > 0 else 0
        )

    return top


# --------------------------------------------------
# RECOMMENDATIONS
# --------------------------------------------------

def make_recommendations(v):

    tips = []

    if v["BMI"] >= 25:
        tips.append(
            "Choose balanced meals and regular movement."
        )

    if v["Exercise_Frequency"] in (
        "Rarely",
        "1-2 times/week"
    ):
        tips.append(
            "Gradually increase physical activity."
        )

    if v["Diet_Type"] == "Unhealthy":
        tips.append(
            "Add more vegetables and whole grains to meals."
        )

    if v["Smoking"] == "Yes":
        tips.append(
            "Consider support to stop smoking."
        )

    if v["Sleep_Hours"] < 7:
        tips.append(
            "Try to maintain a consistent sleep schedule."
        )

    if v["Stress_Score"] >= 7:
        tips.append(
            "Practice stress-management techniques."
        )

    if v["Heredity"] == "Yes":
        tips.append(
            "Discuss family history and screening with a clinician."
        )

    if not tips:
        tips.append(
            "Continue healthy habits and appropriate screening."
        )

    return tips


# --------------------------------------------------
# INPUT VALIDATION
# --------------------------------------------------

def validate(values):

    required_features = set(FEATURES)

    if set(values.keys()) != required_features:
        missing = required_features - set(values.keys())
        extra = set(values.keys()) - required_features

        raise ValueError(
            f"Invalid input fields. Missing: {list(missing)}. "
            f"Unexpected: {list(extra)}."
        )

    for feature in NUMERIC:
        try:
            values[feature] = float(values[feature])
        except (TypeError, ValueError):
            raise ValueError(
                f"{feature} must be a valid number."
            )

    if not (
        10 <= values["BMI"] <= 80
        and 18 <= values["Age"] <= 120
        and 0 <= values["Stress_Score"] <= 10
        and 0 <= values["Sleep_Hours"] <= 24
    ):
        raise ValueError(
            "Check the numeric input ranges."
        )

    for feature in CATEGORICAL:
        if values[feature] not in OPTIONS[feature]:
            raise ValueError(
                f"Invalid selection for {feature}."
            )


# --------------------------------------------------
# PREDICTION
# --------------------------------------------------

def predict(values):

    patient = pd.DataFrame(
        [values],
        columns=FEATURES
    )

    probability = model.predict_proba(patient)[0][1]

    return round(float(probability) * 100, 1)


# --------------------------------------------------
# PERSONALIZED LIFESTYLE GUIDE
# --------------------------------------------------

def personalized_lifestyle_guide(values, explanations):

    guide = []

    feature_strength = {}

    for item in explanations:

        name = item["name"].lower()
        strength = abs(float(item["value"]))

        for feature in FEATURES:

            readable = feature.replace("_", " ").lower()

            if name == readable or name.startswith(readable + " "):
                feature_strength[feature] = max(
                    feature_strength.get(feature, 0),
                    strength
                )

    def priority(feature):
        return feature_strength.get(feature, 0)

    def add(feature, title, explanation, actions):

        guide.append({
            "feature": feature,
            "title": title,
            "explanation": explanation,
            "actions": actions,
            "priority": priority(feature)
        })

    bmi = values["BMI"]
    sleep = values["Sleep_Hours"]
    stress = values["Stress_Score"]

    if bmi >= 25:
        add(
            "BMI",
            "Build healthy weight-management habits",
            f"Your BMI is {bmi:.1f}. BMI is a screening measure, "
            "not a complete assessment of your health.",
            [
                "Choose balanced portions and include vegetables, whole grains, and protein-rich foods.",
                "Start with comfortable daily movement and increase gradually.",
                "Avoid crash diets; focus on habits you can maintain."
            ]
        )

    if sleep < 7:
        add(
            "Sleep_Hours",
            "Improve your sleep routine",
            f"You reported {sleep:g} hours of sleep per night.",
            [
                "Aim for 7–9 hours of sleep if you are an adult.",
                "Keep a consistent sleep and wake-up schedule.",
                "Reduce caffeine late in the day and limit screens before bed."
            ]
        )

    if stress >= 7:
        add(
            "Stress_Score",
            "Create a daily stress-management routine",
            f"Your reported stress score is {stress:g}/10.",
            [
                "Try 5–10 minutes of breathing exercises or mindfulness.",
                "Include short walks and regular breaks in your day.",
                "Speak with someone you trust or a professional if stress persists."
            ]
        )

    exercise = values["Exercise_Frequency"]

    if exercise in ["Rarely", "1-2 times/week"]:
        add(
            "Exercise_Frequency",
            "Increase physical activity gradually",
            f"Your current exercise frequency is {exercise}.",
            [
                "Begin with a 10–15 minute walk on most days.",
                "Gradually work toward 150 minutes of moderate activity weekly.",
                "Include muscle-strengthening activities twice a week when appropriate for your health."
            ]
        )

    diet = values["Diet_Type"]

    if diet in ["Unhealthy", "Moderate"]:
        add(
            "Diet_Type",
            "Make your meals more balanced",
            f"You described your diet as {diet.lower()}.",
            [
                "Add vegetables, legumes, and fiber-rich foods regularly.",
                "Replace sugary drinks with water or unsweetened alternatives.",
                "Choose minimally processed foods more often."
            ]
        )

    if values["Smoking"] == "Yes":
        add(
            "Smoking",
            "Work toward stopping smoking",
            "Smoking is a modifiable health risk factor.",
            [
                "Set a realistic quit plan.",
                "Seek support from a healthcare professional or quit service.",
                "Avoid secondhand smoke when possible."
            ]
        )

    if values["Alcohol"] in ["Moderate", "High"]:
        add(
            "Alcohol",
            "Review alcohol consumption",
            f"You selected {values['Alcohol'].lower()} alcohol consumption.",
            [
                "Consider reducing alcohol consumption.",
                "Include alcohol-free days.",
                "Discuss safer limits with a healthcare professional."
            ]
        )

    if values["Heredity"] == "Yes":
        add(
            "Heredity",
            "Be proactive about family history",
            "You reported a family history of diabetes. "
            "This cannot be changed, but awareness can support prevention.",
            [
                "Discuss your family history with a healthcare professional.",
                "Ask whether diabetes screening is appropriate for you.",
                "Continue building sustainable nutrition and activity habits."
            ]
        )

    guide.sort(
        key=lambda item: item["priority"],
        reverse=True
    )

    if not guide:
        guide.append({
            "feature": "General",
            "title": "Maintain your healthy routines",
            "explanation": (
                "Your reported lifestyle factors do not trigger "
                "the specific improvement suggestions in this guide."
            ),
            "actions": [
                "Maintain regular physical activity.",
                "Continue balanced eating and consistent sleep.",
                "Follow recommended preventive health screening."
            ],
            "priority": 0
        })

    for index, item in enumerate(guide):
        item["rank"] = index + 1
        item["top_contributor"] = item["priority"] > 0

    return guide


# --------------------------------------------------
# API: HEALTH CHECK
# --------------------------------------------------

@app.route("/api/health", methods=["GET"])
def health():

    return jsonify({
        "status": "success",
        "message": "Python ML service is running."
    })


# --------------------------------------------------
# API: FRONTEND CONFIGURATION
# --------------------------------------------------

@app.route("/api/config", methods=["GET"])
def config():

    return jsonify({
        "status": "success",
        "numeric": NUMERIC,
        "categorical": CATEGORICAL,
        "options": OPTIONS
    })


# --------------------------------------------------
# API: DIABETES PREDICTION
# --------------------------------------------------

@app.route("/api/predict", methods=["POST"])
def prediction():

    try:

        data = request.get_json(silent=True)

        if not isinstance(data, dict):
            return jsonify({
                "status": "error",
                "message": "Request body must contain valid JSON."
            }), 400

        values = data.get("values")

        if not isinstance(values, dict):
            return jsonify({
                "status": "error",
                "message": "Patient values are required."
            }), 400

        validate(values)

        probability = predict(values)

        result = (
            "Higher model-estimated likelihood"
            if probability >= 50
            else "Lower model-estimated likelihood"
        )

        explanations = explain_prediction(values)

        tips = make_recommendations(values)

        lifestyle_guide = personalized_lifestyle_guide(
            values,
            explanations
        )

        # ------------------------------------------
        # WHAT-IF SIMULATION
        # ------------------------------------------

        simulated_probability = None

        simulation = data.get("simulation")

        if simulation is not None:

            if not isinstance(simulation, dict):
                raise ValueError(
                    "Simulation must be a JSON object."
                )

            simulated = values.copy()

            for feature, value in simulation.items():

                if feature not in [
                    "BMI",
                    "Sleep_Hours",
                    "Stress_Score",
                    "Diet_Type",
                    "Exercise_Frequency",
                    "Smoking",
                    "Alcohol"
                ]:
                    raise ValueError(
                        f"Unsupported simulation field: {feature}"
                    )

                simulated[feature] = value

            validate(simulated)

            simulated_probability = predict(simulated)

        return jsonify({

            "status": "success",

            "result": result,

            "probability": probability,

            "values": values,

            "explanations": explanations,

            "tips": tips,

            "lifestyle_guide": lifestyle_guide,

            "simulated_probability": simulated_probability

        })

    except (ValueError, KeyError) as exc:

        return jsonify({
            "status": "error",
            "message": str(exc)
        }), 400

    except Exception as exc:

        app.logger.exception("Prediction failed.")

        return jsonify({
            "status": "error",
            "message": "Prediction failed. Check the Python ML service logs."
        }), 500


# --------------------------------------------------
# RUN PYTHON ML SERVICE
# --------------------------------------------------

if __name__ == "__main__":

    app.run(
        host="127.0.0.1",
        port=5001,
        debug=True
    )
