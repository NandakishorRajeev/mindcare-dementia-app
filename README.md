# mindcare-dementia-app
Dementia Risk Detection App - College Mini Project


# MindCare — Dementia Risk Detection

A passive behavioural monitoring web app for early dementia risk detection.

## Tech Stack
- Backend: Python + FastAPI + SQLite
- Frontend: Plain HTML + CSS + JavaScript  
- ML Model: scikit-learn Stacking Ensemble (RF + GB + LR)
- Auth: JWT + bcrypt

## How to Run

Step 1 — Install packages:
pip install fastapi uvicorn python-jose bcrypt reportlab joblib scikit-learn numpy

Step 2 — Start the backend:
cd backend
python -m uvicorn main:app --reload --port 8000

Step 3 — Open the frontend:
Open frontend/pages/index.html with VS Code Live Server

API docs: http://localhost:8000/docs

## Project Structure
- ml/          → Machine learning model
- backend/     → FastAPI server and database  
- frontend/    → HTML pages, CSS, JavaScript

## References
- Torabgar et al. (2025) JMIR Serious Games
- Saxena & Khan (2025) HEALTHINF
