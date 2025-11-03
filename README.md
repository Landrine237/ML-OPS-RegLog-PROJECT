# Mini-Projet Machine Learning : Prédiction de Maladie Cardiaque

Ce projet a pour objectif de prédire si un patient est à risque de **maladie cardiaque** à partir de données médicales.  
L’API expose ensuite un modèle **de régression logistique**, collecte des **métriques pertinente avec Prometheus** et les visualise via **Grafana** afin de **suivre le modèle et la santé des patients**.

---

## Dataset et Description des Colonnes

| Colonne | Description |
|---------|-------------|
| `age` | Âge du patient (en années) |
| `sex` | Sexe du patient (1 = homme, 0 = femme) |
| `cp` | Type de douleur thoracique : <br>0 = Angine typique <br>1 = Angine atypique <br>2 = Douleur non-angineuse <br>3 = Asymptomatique |
| `trestbps` | Pression artérielle au repos (mm Hg) |
| `chol` | Cholestérol sérique (mg/dL) |
| `fbs` | Glycémie à jeun : <br>1 = > 120 mg/dL <br>0 = ≤ 120 mg/dL |
| `restecg` | Résultat électrocardiographique au repos : <br>0 = Normal <br>1 = Anomalie ST-T <br>2 = Hypertrophie ventriculaire gauche |
| `thalach` | Fréquence cardiaque maximale atteinte lors de l’exercice |
| `exang` | Angine induite par l’exercice : <br>1 = Oui <br>0 = Non |
| `oldpeak` | Dépression ST induite par l’exercice par rapport au repos |
| `slope` | Pente du segment ST au pic de l’exercice : <br>0 = Ascendante <br>1 = Plate <br>2 = Descendante |
| `ca` | Nombre de vaisseaux principaux colorés par fluoroscopie (0-3) |
| `thal` | Thalassémie : <br>3 = Normal <br>6 = Déficit fixe <br>7 = Déficit réversible |
| `target` | Maladie cardiaque ou non : <br>1 = Oui <br>0 = Non (colonne cible) |

---

## Architecture du projet
![architecture.png](architecture.png)  
Schéma illustrant la structure et les interactions entre l’API Flask, Prometheus et Grafana.

---

## Aperçu dans VSCode
![appercu.png](appercu.png)  
Capture d’écran montrant le code et la structure de l’API dans VSCode.

---

## Test de l’API dans Postman
![postman.png](postman.png)  
Test de l’API `/predict` avec un exemple de payload JSON.

---

## Description des métriques Prometheus

| Métrique | Type | Rôle / Insights |
|-----------|------|----------------|
| `heart_disease_request_total` | Counter | Nombre total de requêtes reçues → suivi de l’usage de l’API |
| `heart_disease_response_time_seconds` | Histogram | Temps de réponse des requêtes → performance de l’API |
| `heart_disease_avg_trestbps` | Gauge | Pression artérielle moyenne → indicateur de risque cardiovasculaire |
| `heart_disease_prediction_probability` | Histogram | Distribution des probabilités → confiance et stabilité du modèle |
| `heart_disease_positive_total` / `heart_disease_negative_total` | Counter | Nombre de prédictions positives/négatives → proportion de cas à risque |

---

## Visualisation dans Grafana

Illustration :
 
![grafana1.png](grafana1.png)

![grafana2.png](grafana2.png)

> Les dashboards se mettent à jour en temps réel.

---

## Structure du projet

- **app.py** : API Flask exposant le modèle et les métriques Prometheus  
- **model.pkl** : Modèle entraîné  
- **requirements.txt** : Dépendances Python  
- **Dockerfile** : Containerisation de l’application  
- **docker-compose.yml** : Pour lancer l’API, Prometheus et Grafana ensemble  
- **images/** : Aperçus VSCode, Postman et Grafana

---

## Technologies utilisées

- **Python** (Flask, scikit-learn, statsmodels…)  
- **Prometheus** pour la collecte des métriques  
- **Grafana** pour visualisation des métriques  
- **Docker & Docker Compose** pour containeriser l’application et orchestrer plusieurs services  
- **Postman** pour tester l’API  

---

## ❤️🙂 Merci pour votre visite !

