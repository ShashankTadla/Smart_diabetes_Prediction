# Smart Diabetes Prediction

A full-stack machine learning application that provides an educational, model-based diabetes risk assessment using health and lifestyle information. The application also presents model explanations and personalized lifestyle guidance through a responsive web interface.

## Features

- **Diabetes Prediction:** Submit health and lifestyle details to receive a model-based prediction.
- **Model Explainability:** View feature contributions using SHAP visualizations.
- **Personalized Lifestyle Guide:** Get lifestyle suggestions based on the submitted information.
- **Additional Health Tips:** View general health and wellness recommendations.
- **What-If Simulator:** Explore how changing selected inputs affects the model's prediction.
- **Patient Summary:** Review the information submitted for the prediction.
- **Responsive Interface:** Use the application on desktop and smaller screens.

## Technology Stack

| Layer | Technologies |
|---|---|
| Frontend | React.js, Vite, CSS |
| Backend | Node.js, Express.js, Axios |
| Machine Learning API | Python, Flask |
| Machine Learning | Scikit-learn, Pandas, NumPy |
| Explainability | SHAP |
| Visualization | Recharts |
| Model Storage | Joblib |

## Application Architecture

```text
React Frontend (Port 5173)
        |
        | HTTP Requests
        v
Node.js + Express Backend (Port 5000)
        |
        | Axios
        v
Python Flask ML Service (Port 5001)
        |
        v
Trained Scikit-learn Model
        |
        v
Prediction + SHAP Explanations
        |
        v
Results returned to the React interface
```

## Project Structure

```text
Smart_diabetes_Prediction/
│
├── frontend/
│   ├── src/
│   │   ├── App.jsx
│   │   ├── main.jsx
│   │   ├── index.css
│   │   └── style.css
│   ├── index.html
│   └── package.json
│
├── backend/
│   ├── server.js
│   └── package.json
│
├── ml/
│   ├── app.py
│   ├── train_model.py
│   ├── evaluate_models.py
│   ├── diabetes_model.joblib
│   ├── dataset.csv
│   └── requirements.txt
│
├── .gitignore
└── README.md
```

## Getting Started

### Prerequisites

Install the following:

- Node.js and npm
- Python 3
- pip

### 1. Clone the repository

```bash
git clone https://github.com/ShashankTadla/Smart_diabetes_Prediction.git
cd Smart_diabetes_Prediction
```

### 2. Set up the Python environment

From the project root:

```bash
python -m venv .venv
```

Activate it on Windows:

```bash
.venv\Scripts\activate
```

Install the Python dependencies:

```bash
pip install -r ml/requirements.txt
```

### 3. Start the Flask machine learning service

Open a terminal at the project root:

```bash
python ml/app.py
```

The Flask service runs on:

```text
http://127.0.0.1:5001
```

### 4. Start the Express backend

Open a second terminal:

```bash
cd backend
npm install
npm run dev
```

The Express backend runs on:

```text
http://localhost:5000
```

### 5. Start the React frontend

Open a third terminal:

```bash
cd frontend
npm install
npm run dev
```

Open the Vite URL shown in the terminal, normally:

```text
http://localhost:5173
```

Keep all three services running while using the application.

## API Endpoints

The Express backend exposes the following endpoints:

| Method | Endpoint | Description |
|---|---|---|
| GET | `/api/health` | Checks service availability |
| GET | `/api/config` | Retrieves prediction form configuration |
| POST | `/api/predict` | Sends input data for a prediction |

The Express backend forwards requests to the Python Flask machine learning service.

## Machine Learning

The project uses a trained Scikit-learn Logistic Regression pipeline for prediction. The model is stored using Joblib and loaded by the Flask service.

SHAP is used to explain feature contributions and help users understand which input features influenced the model's output.

## Disclaimer

This application is developed for educational and project demonstration purposes only. Its predictions are model-generated estimates and must not be treated as a medical diagnosis or a substitute for professional medical advice.

## Future Improvements

- Improve model performance and validation.
- Add additional model evaluation and monitoring.
- Enhance accessibility and user experience.
- Explore secure user accounts and prediction history.
