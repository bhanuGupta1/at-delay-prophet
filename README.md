---
title: AT Delay Prophet
emoji: 🚌
colorFrom: blue
colorTo: indigo
sdk: streamlit
sdk_version: 1.35.0
app_file: app.py
pinned: false
---

# AT Delay Prophet

A real-time bus delay prediction engine built on Auckland Transport's live GTFS-RT API.

Predicts arrival delays at the stop level using XGBoost + SHAP explainability and a PyTorch LSTM, with a live Auckland map dashboard.

Directly addresses gaps identified in the NZ Auditor-General's May 2025 report on AT's manual disruption management.
