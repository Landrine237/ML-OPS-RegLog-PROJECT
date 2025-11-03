from flask import Flask, request, jsonify
import joblib
import pandas as pd
import time
import statsmodels.api as sm
from prometheus_client import Counter, Gauge, Histogram, generate_latest, CONTENT_TYPE_LATEST, start_http_server

app = Flask(__name__)

# Chargement du modele
model = joblib.load("model.pkl")
print("Modele charge avec succes")

# -------------------------------
# METRIQUES PROMETHEUS
# -------------------------------
#Nombre total de requetes
REQUEST_COUNT = Counter(
    "heart_disease_request_total",
    "Nombre total de requêtes de prédiction"
)
#Temps de reponse des requetes
RESPONSE_TIME = Histogram(
    "heart_disease_response_time_seconds",
    "Temps de réponse des requêtes (en secondes)"
)
#Age moyen des patients
AGE_AVG = Gauge(
    "heart_disease_avg_age",
    "Âge moyen des patients"
)
#Pression arterielle moyenne
BP_AVG = Gauge(
    "heart_disease_avg_trestbps",
    "Pression artérielle moyenne (mm Hg)"
)
#Nombre de predictions positives et negatives
PRED_POSITIVE = Counter(
    "heart_disease_positive_total",
    "Nombre total de prédictions positives (malade)"
)

PRED_NEGATIVE = Counter(
    "heart_disease_negative_total",
    "Nombre total de prédictions négatives (non malade)"
)
#Distribution des probabilites (histogramme)
PRED_PROBA = Histogram(
    "heart_disease_prediction_probability",
    "Distribution des probabilités de prédiction du modèle",
    buckets=[0, 0.2, 0.4, 0.6, 0.8, 1.0]
)

# -------------------------------
# ROUTE DE PREDICTION
# -------------------------------
@app.route("/predict", methods=["POST"])
@RESPONSE_TIME.time()  # mesure automatique du temps de reponse
def predict():
    REQUEST_COUNT.inc()
    start_time = time.time()

    try:
        data = request.get_json()
        input_df = pd.DataFrame([data])

        # One-hot encoding identique à l'entraînement
        categorical_features = ['cp', 'restecg', 'slope', 'ca', 'thal']
        input_df = pd.get_dummies(input_df, columns=categorical_features)

        # Ajout de la constante
        input_df = sm.add_constant(input_df, has_constant='add')

        # Colonnes exactes attendues par le modèle (celles du notebook)
        expected_columns = [
            'const',
            'age', 'sex', 'trestbps', 'chol', 'fbs', 'thalach',
            'exang', 'oldpeak',
            'cp_1', 'cp_2', 'cp_3',
            'restecg_1', 'restecg_2',
            'slope_1', 'slope_2',
            'ca_1', 'ca_2', 'ca_3', 'ca_4',
            'thal_1', 'thal_2', 'thal_3'
        ]

        # Ajout des colonnes manquantes a 0
        for col in expected_columns:
            if col not in input_df.columns:
                input_df[col] = 0

        # Reordonnation des colonnes
        input_df = input_df[expected_columns]

        # Realignement exact sur les colonnes du modele
        expected_columns = model.model.exog_names
        input_df = input_df.reindex(columns=expected_columns, fill_value=0)

        input_df = input_df.astype(float)

        # Prediction
        proba = float(model.predict(input_df).iloc[0])
        prediction = int(proba > 0.52)

        # -------------------------------
        # MISE À JOUR DES METRIQUES
        # -------------------------------
        AGE_AVG.set(input_df["age"].mean())
        BP_AVG.set(input_df["trestbps"].mean())
        PRED_PROBA.observe(proba)

        if prediction == 1:
            PRED_POSITIVE.inc()
        else:
            PRED_NEGATIVE.inc()

        print(f"Prédiction traitée en {time.time() - start_time:.3f}s")

        return jsonify({
            "Probabilité de maladie cardiaque": round(float(proba), 2),
            "Prédiction (1=malade, 0=non malade)": prediction
        })

    except Exception as e:
        print(f"Erreur : {e}")
        return jsonify({"error": str(e)}), 400

# -------------------------------
# ROUTE PROMETHEUS
# -------------------------------
@app.route("/metrics")
def metrics():
    return generate_latest(), 200, {"Content-Type": CONTENT_TYPE_LATEST}


# -------------------------------
# LANCEMENT DU SERVEUR
# -------------------------------
if __name__ == "__main__":
    print("🚀 Application Flask lancée sur le port 5000")
    app.run(host="0.0.0.0", port=5000, debug=True, use_reloader=False)
