#!/bin/bash
# ─────────────────────────────────────────────────────────────
# AT Delay Prophet — Quick Start
# Run this script to go from zero to a working demo in ~5 minutes
# ─────────────────────────────────────────────────────────────

set -e

echo ""
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "  AT Delay Prophet — Setup & Launch"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo ""

# Step 1: Install dependencies
echo "▶ Step 1/4: Installing dependencies..."
pip install -r requirements.txt -q
echo "  ✓ Dependencies installed"
echo ""

# Step 2: Generate simulated data (no API key needed)
echo "▶ Step 2/4: Generating 21 days of simulated AT delay data..."
python simulate_data.py --days 21
echo "  ✓ Data ready"
echo ""

# Step 3: Train XGBoost model
echo "▶ Step 3/5: Training XGBoost model + computing SHAP values..."
python model.py
echo "  ✓ XGBoost trained — check models/shap_summary.png"
echo ""

# Step 4: Train LSTM model + compare
echo "▶ Step 4/5: Training LSTM model (PyTorch) + comparing models..."
python lstm_model.py
echo "  ✓ LSTM trained — check models/model_comparison.png"
echo ""

# Step 5: Launch dashboard
echo "▶ Step 5/5: Launching Streamlit dashboard..."
echo ""
echo "  Open your browser at: http://localhost:8501"
echo ""
streamlit run dashboard/app.py
