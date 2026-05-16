# Hugging Face Spaces entry point
# HF looks for app.py at the root — this just forwards to the dashboard

import subprocess
import sys
import os

# Run setup if models don't exist yet
if not os.path.exists("models/xgb_delay_model.json"):
    print("No model found — generating data and training...")
    subprocess.run([sys.executable, "simulate_data.py", "--days", "14"], check=True)
    subprocess.run([sys.executable, "model.py"], check=True)

# Import and run the dashboard
exec(open("dashboard/app.py").read())
