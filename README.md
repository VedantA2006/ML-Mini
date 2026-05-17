# Stock Market Trend Prediction

A full-stack machine learning web application to predict stock market trends.

## Project Info
- **Task:** Task 2 (Regression) + Task 5 (Ensemble) + Task 6 (Analysis)

## Setup Instructions

### Backend
1. Open a terminal and navigate to the backend directory:
   ```bash
   cd backend
   ```
2. Install Python dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Start the FastAPI server:
   ```bash
   python app.py
   ```
   *The API will be available at `http://localhost:8000`*

### Frontend
1. Open a new terminal and navigate to the frontend directory:
   ```bash
   cd frontend
   ```
2. Install Node dependencies:
   ```bash
   npm install
   ```
3. Start the React development server:
   ```bash
   npm run dev
   ```
   *The dashboard will be available at `http://localhost:5173`*

## Project Execution Steps
1. Start backend (port 8000)
2. Start frontend (port 5173)
3. Open browser at `http://localhost:5173`
4. Enter ticker symbol and date range
5. Click **Run Analysis**
6. Navigate sections to view results

## GitHub Repository Structure
```text
stock-ml-project/
├── backend/
│   ├── app.py                     # FastAPI application & endpoints
│   ├── config.py                  # Central hyperparameters & configuration
│   ├── data_fetcher.py            # yfinance data retrieval
│   ├── feature_engineering.py     # Lag, rolling, technical features
│   ├── evaluator.py               # Metrics & comparison logic
│   ├── models/
│   │   ├── regression_models.py   # Linear, Ridge, Lasso, Poly, SVR
│   │   └── ensemble_models.py     # RF, XGB, GB, AdaBoost
│   └── requirements.txt
├── frontend/
│   ├── package.json
│   ├── tailwind.config.js         # Using Tailwind v4 via Vite plugin
│   ├── src/
│   │   ├── App.jsx                # Layout & Routing
│   │   ├── index.css              # Global styles & theme
│   │   ├── components/            # Sidebar, MetricsTable, ChartWrapper
│   │   └── pages/                 # ControlPanel, Results
└── notebooks/
    └── stock_prediction.ipynb     # Jupyter Notebook replication
```

## Models Implemented
This project evaluates the following 9 models on the dataset:

**Regression Models (5):**
1. Linear Regression
2. Ridge Regression
3. Polynomial Regression (Degree 2)
4. Lasso Regression
5. Support Vector Regression (SVR - RBF Kernel)

**Ensemble Models (4):**
6. Random Forest Regressor
7. XGBoost Regressor
8. Gradient Boosting Regressor
9. AdaBoost Regressor

## Dataset Source
Raw OHLCV (Open, High, Low, Close, Volume) data is fetched dynamically from **Yahoo Finance** via the `yfinance` Python library. It is then preprocessed to generate 13 predictive features.
