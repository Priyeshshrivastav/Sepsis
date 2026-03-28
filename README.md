# 👨🏼‍⚕️ Healthcare AI Agent for Sepsis Detection

Sepsis is a life-threatening medical emergency. This AI Agent helps clinicians by processing patient vitals and lab results to detect sepsis risk early, allowing for immediate life-saving interventions.

---

## 🧪 Project Overview

This is an **AI-Driven Sepsis Predictor** that processes 10+ clinical parameters to provide real-time risk assessments, clinical alerts, and suggested actions.

### Key Features:
1.  **XGBoost Risk Scoring**: Uses a pre-trained XGBoost model to generate a precise risk probability (0.0 to 1.0).
2.  **Clinical Rule Engine**: Evaluates essential clinical thresholds (e.g., High Lactate, Low Blood Pressure) alongside AI risk.
3.  **Mandatory Safety Overrides**: Implements clinical safety rules (Lactate > 3.0 or SBP < 90) to force an **ESCALATE** decision even if the AI score is low.
4.  **Automatic Feature Engineering**: Automatically calculates the **Shock Index** (Heart Rate / Systolic BP) and handles strict input ordering.
5.  **Smart Scaling**: Automatically detects and scales WBC and Platelets from raw counts (e.g., 18,000) to k-units (e.g., 18.0) as expected by the model.
6.  **Human-Readable Explanations**: Provides clear, medical-grade rationales for every assessment.

---

## ⚙️ How It Works (Workflow)

1.  **Vitals Intake**: Clinical parameters are entered via the Streamlit dashboard or sent to the REST API.
2.  **Input Pipeline (Backend)**: 
    -   **Validation**: Each input is validated using Pydantic schemas.
    -   **Transformation**: The `prepare_input` function calculates the **Shock Index** and scales WBC/Platelets.
    -   **Model Prediction**: The model generates a risk probability using the strictly ordered 11-feature vector.
3.  **Decision & Logic Strategy**:
    -   Combines the AI risk score with the clinical rule engine.
    -   Prioritizes **Safety Overrides** for immediate escalation of critical patients.
4.  **Actionable Output**: Returns a JSON object (or UI display) with risk, alerts, decision (ESCALATE, MONITOR, STABLE), and missing actions (e.g., "Start IV Fluids").

---

## 🛠️ Technical Stack

-   **Backend Framework**: FastAPI (Uvicorn)
-   **Machine Learning**: XGBoost (XGBClassifier)
-   **Frontend Interaction**: Streamlit
-   **Core Libraries**: Pandas, NumPy, Joblib, Pydantic, Requests

---

## 🚀 Getting Started

### 1. Start the Backend API:
```powershell
python main.py
```
*The API server will be active at `http://localhost:8000`.*

### 2. Start the Streamlit Dashboard:
```powershell
python -m streamlit run ui.py
```
*The dashboard will open at `http://localhost:8501`.*

---

## ⚠️ Disclaimer
This is an AI-assisted decision support tool. It should not replace experienced clinical judgment. Always consult with a medical professional for final treatment decisions.
