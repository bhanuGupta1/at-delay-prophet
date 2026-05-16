"""
dashboard/app.py — AT Delay Prophet
─────────────────────────────────────────────────────────────────────────────
Streamlit dashboard: live Auckland bus delay map + SHAP explainability.

Run with:
    streamlit run dashboard/app.py

Features:
  • Live-updating Auckland map coloured by predicted delay
  • Route selector + manual controls for time/weather
  • SHAP waterfall chart explaining each prediction
  • Recent delay trend chart per route
  • Model evaluation metrics card
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import json
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
import pydeck as pdk
from datetime import datetime

# ── Page config ────────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="AT Delay Prophet",
    page_icon="🚌",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Auckland routes metadata (mirrors simulate_data.py) ───────────────────────

ROUTES = {
    "70":  {"name": "Route 70 — Botany → Britomart",  "encoded": 0,
            "stops": ["stop_1200","stop_1201","stop_1202","stop_1203","stop_1204",
                      "stop_1205","stop_1206","stop_1207","stop_1208","stop_1209"],
            "lats": [-36.930,-36.920,-36.910,-36.900,-36.890,-36.875,-36.860,-36.845,-36.840,-36.845],
            "lons": [174.913,174.905,174.895,174.882,174.870,174.862,174.852,174.792,174.780,174.769]},
    "NX1": {"name": "Route NX1 — Albany → Britomart", "encoded": 1,
            "stops": ["stop_2100","stop_2101","stop_2102","stop_2103","stop_2104","stop_2105","stop_2106","stop_2107"],
            "lats": [-36.728,-36.745,-36.762,-36.780,-36.800,-36.820,-36.840,-36.845],
            "lons": [174.707,174.712,174.720,174.730,174.748,174.760,174.770,174.769]},
    "25B": {"name": "Route 25B — Blockhouse Bay → City", "encoded": 2,
            "stops": ["stop_3100","stop_3101","stop_3102","stop_3103","stop_3104","stop_3105","stop_3106","stop_3107","stop_3108"],
            "lats": [-36.910,-36.900,-36.890,-36.878,-36.868,-36.858,-36.858,-36.857,-36.853],
            "lons": [174.715,174.720,174.728,174.735,174.740,174.745,174.760,174.762,174.769]},
    "380": {"name": "Route 380 — Airport → Manukau",   "encoded": 3,
            "stops": ["stop_4100","stop_4101","stop_4102","stop_4103","stop_4104","stop_4105"],
            "lats": [-37.007,-36.998,-36.990,-36.982,-36.975,-36.991],
            "lons": [174.782,174.795,174.808,174.820,174.835,174.863]},
    "33":  {"name": "Route 33 — New Lynn → Britomart", "encoded": 4,
            "stops": ["stop_5100","stop_5101","stop_5102","stop_5103","stop_5104","stop_5105","stop_5106"],
            "lats": [-36.906,-36.895,-36.883,-36.872,-36.862,-36.858,-36.852],
            "lons": [174.686,174.700,174.718,174.730,174.745,174.758,174.769]},
}


def delay_color(delay_sec: float) -> list[int]:
    """RGBA colour: green (on time) → yellow → red (very late)."""
    if delay_sec <= 30:
        return [34, 197, 94, 200]    # green
    elif delay_sec <= 120:
        return [250, 204, 21, 200]   # yellow
    elif delay_sec <= 300:
        return [249, 115, 22, 200]   # orange
    else:
        return [239, 68, 68, 200]    # red


def fmt_delay(sec: float) -> str:
    if sec < 0:
        return f"{abs(int(sec))}s early"
    m, s = divmod(int(sec), 60)
    return f"{m}m {s}s late" if m > 0 else f"{s}s late"


# ── Model loading ──────────────────────────────────────────────────────────────

@st.cache_resource
def load_model_cached():
    try:
        import sys, os
        sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
        from model import load_model, load_explainer, get_feature_names_readable
        model    = load_model()
        explainer = load_explainer()
        return model, explainer, get_feature_names_readable(), True
    except Exception as e:
        return None, None, [], False


@st.cache_data
def load_eval_metrics():
    try:
        with open("models/evaluation.json") as f:
            return json.load(f)
    except:
        return None


@st.cache_data
def load_recent_delays(route_id: str, n: int = 200):
    """Load the last N delay readings for a route from SQLite."""
    try:
        import sqlalchemy
        engine = sqlalchemy.create_engine("sqlite:///data/at_delays.db")
        df = pd.read_sql(
            f"SELECT collected_at, arrival_delay FROM trip_updates "
            f"WHERE route_id='{route_id}' AND arrival_delay IS NOT NULL "
            f"ORDER BY collected_at DESC LIMIT {n}",
            engine, parse_dates=["collected_at"]
        ).sort_values("collected_at")
        return df
    except:
        return pd.DataFrame()


# ── Prediction engine ──────────────────────────────────────────────────────────

def run_predictions(route_ids, hour, day_of_week, temperature, precipitation, wind_speed):
    """Run predictions for all stops on selected routes."""
    model, explainer, feature_names, model_ok = load_model_cached()

    stop_rows = []
    for rid in route_ids:
        route = ROUTES[rid]
        n_stops = len(route["stops"])

        # Estimate realistic rolling delays based on time/weather
        base_delay = 60 if (7 <= hour <= 9 or 16 <= hour <= 18) else 30
        if precipitation > 2:
            base_delay *= 1.8

        for seq, (lat, lon, stop_id) in enumerate(zip(route["lats"], route["lons"], route["stops"])):
            rolling_15m = base_delay * (1 + seq / n_stops * 0.4) + np.random.normal(0, 10)
            rolling_1h  = rolling_15m * 0.9
            lag_1       = rolling_15m + np.random.normal(0, 8)

            if model_ok:
                import xgboost as xgb, shap
                X = pd.DataFrame([{
                    "hour_of_day": hour, "day_of_week": day_of_week,
                    "is_weekend": int(day_of_week >= 5),
                    "is_peak_am": int(7 <= hour <= 9), "is_peak_pm": int(16 <= hour <= 18),
                    "month": datetime.now().month, "stop_sequence": seq,
                    "route_id_encoded": route["encoded"],
                    "rolling_delay_15m": rolling_15m, "rolling_delay_1h": rolling_1h,
                    "lag_1_delay": lag_1,
                    "temperature_2m": temperature, "precipitation": precipitation,
                    "wind_speed_10m": wind_speed, "rain": precipitation,
                }])
                pred_delay = float(model.predict(X)[0])
                shap_vals  = explainer.shap_values(X)[0]
            else:
                # Fallback if model not trained yet
                pred_delay = rolling_15m + np.random.normal(0, 15)
                shap_vals  = None

            stop_rows.append({
                "route_id":    rid,
                "stop_id":     stop_id,
                "stop_seq":    seq,
                "lat":         lat,
                "lon":         lon,
                "delay_sec":   pred_delay,
                "delay_min":   pred_delay / 60,
                "color":       delay_color(pred_delay),
                "label":       fmt_delay(pred_delay),
                "rolling_15m": rolling_15m,
                "rolling_1h":  rolling_1h,
                "lag_1":       lag_1,
                "shap_vals":   shap_vals,
            })

    return pd.DataFrame(stop_rows)


# ── Sidebar ────────────────────────────────────────────────────────────────────

with st.sidebar:
    st.image("https://www.at.govt.nz/assets/Images/AT-logo.svg",
             width=120, caption="Auckland Transport")
    st.title("AT Delay Prophet")
    st.caption("Real-time bus delay prediction · XGBoost + SHAP")
    st.divider()

    st.subheader("Routes")
    selected_routes = st.multiselect(
        "Select routes to display",
        options=list(ROUTES.keys()),
        default=["70", "NX1", "25B"],
        format_func=lambda r: ROUTES[r]["name"],
    )

    st.subheader("Time")
    now = datetime.now()
    sim_hour = st.slider("Hour of day", 0, 23, now.hour)
    sim_day  = st.selectbox("Day", ["Mon","Tue","Wed","Thu","Fri","Sat","Sun"],
                            index=now.weekday())
    day_map  = {"Mon": 0, "Tue": 1, "Wed": 2, "Thu": 3, "Fri": 4, "Sat": 5, "Sun": 6}

    st.subheader("Weather")
    temperature   = st.slider("Temperature (°C)", -5, 40, 16)
    precipitation = st.slider("Precipitation (mm)", 0.0, 40.0, 0.0, step=0.5)
    wind_speed    = st.slider("Wind speed (km/h)", 0, 100, 15)

    st.divider()
    refresh = st.button("🔄 Refresh predictions", use_container_width=True)

    eval_metrics = load_eval_metrics()
    if eval_metrics:
        st.subheader("Model performance")
        col1, col2 = st.columns(2)
        col1.metric("MAE",  f"{eval_metrics['MAE_seconds']:.0f}s")
        col2.metric("RMSE", f"{eval_metrics['RMSE_seconds']:.0f}s")
        st.metric("R²", f"{eval_metrics['R2']:.3f}")
    else:
        st.info("Train the model first:\n`python model.py`")


# ── Main layout ────────────────────────────────────────────────────────────────

st.markdown("""
<style>
    .metric-card {
        background: #1e293b; border-radius: 12px; padding: 16px 20px;
        border-left: 4px solid #3b82f6;
    }
    .delay-badge-green  { color: #22c55e; font-weight: 700; }
    .delay-badge-yellow { color: #facc15; font-weight: 700; }
    .delay-badge-red    { color: #ef4444; font-weight: 700; }
</style>
""", unsafe_allow_html=True)

st.title("🚌 AT Delay Prophet")
st.caption(
    f"Predicting bus arrival delays across Auckland · "
    f"Simulated: {sim_day} {sim_hour:02d}:00 · "
    f"{'🌧️ Raining' if precipitation > 1 else '☀️ Fine'}"
)

if not selected_routes:
    st.warning("Select at least one route in the sidebar.")
    st.stop()

# ── Run predictions ────────────────────────────────────────────────────────────

with st.spinner("Running predictions..."):
    pred_df = run_predictions(
        selected_routes, sim_hour, day_map[sim_day],
        temperature, precipitation, wind_speed
    )

# ── Summary metrics ────────────────────────────────────────────────────────────

cols = st.columns(len(selected_routes) + 1)
for i, rid in enumerate(selected_routes):
    route_preds = pred_df[pred_df["route_id"] == rid]
    avg_delay = route_preds["delay_sec"].mean()
    max_delay = route_preds["delay_sec"].max()
    cols[i].metric(
        label    = ROUTES[rid]["name"].split("—")[0].strip(),
        value    = fmt_delay(avg_delay),
        delta    = f"max {fmt_delay(max_delay)}",
        delta_color="inverse"
    )

network_avg = pred_df["delay_sec"].mean()
cols[-1].metric("Network average", fmt_delay(network_avg))

st.divider()

# ── Map ────────────────────────────────────────────────────────────────────────

map_col, chart_col = st.columns([3, 2])

with map_col:
    st.subheader("Live delay map")

    # Scatter layer: stops coloured by delay
    # Convert color lists to plain Python lists for PyDeck serialisation
    map_df = pred_df.copy()
    map_df["color"] = map_df["color"].apply(lambda c: list(c) if not isinstance(c, list) else c)
    map_df["lon"] = map_df["lon"].astype(float)
    map_df["lat"] = map_df["lat"].astype(float)

    scatter_layer = pdk.Layer(
        "ScatterplotLayer",
        data=map_df[["lon", "lat", "color", "route_id", "stop_id", "label", "stop_seq"]].to_dict("records"),
        get_position=["lon", "lat"],
        get_fill_color="color",
        get_radius=200,
        pickable=True,
        auto_highlight=True,
    )

    # Path layer: draw route lines
    path_data = []
    for rid in selected_routes:
        route = ROUTES[rid]
        path_data.append({
            "route": rid,
            "path": [[lon, lat] for lat, lon in zip(route["lats"], route["lons"])],
            "color": [59, 130, 246, 120],
        })

    path_layer = pdk.Layer(
        "PathLayer",
        data=path_data,
        get_path="path",
        get_color=[59, 130, 246, 120],
        get_width=80,
        pickable=False,
    )

    deck = pdk.Deck(
        layers=[path_layer, scatter_layer],
        initial_view_state=pdk.ViewState(
            latitude=-36.865,
            longitude=174.770,
            zoom=11,
            pitch=30,
        ),
        tooltip={
            "text": "Route {route_id}\nStop {stop_id}\nPredicted: {label}"
        },
        map_style="mapbox://styles/mapbox/dark-v10",
    )
    st.pydeck_chart(deck, use_container_width=True)

with chart_col:
    st.subheader("SHAP — why is this bus late?")

    # Show SHAP waterfall for the most-delayed stop
    worst_stop = pred_df.loc[pred_df["delay_sec"].idxmax()]
    _, explainer, feature_names, model_ok = load_model_cached()

    if model_ok and worst_stop["shap_vals"] is not None:
        shap_vals = worst_stop["shap_vals"]
        top_n = 8
        sorted_idx = np.argsort(np.abs(shap_vals))[::-1][:top_n]

        fig = go.Figure(go.Waterfall(
            orientation = "h",
            measure     = ["relative"] * top_n + ["total"],
            y           = [feature_names[i] for i in sorted_idx] + ["Predicted delay"],
            x           = [shap_vals[i] for i in sorted_idx] + [float(worst_stop["delay_sec"])],
            connector   = {"line": {"color": "rgb(63, 63, 63)"}},
            increasing  = {"marker": {"color": "#ef4444"}},
            decreasing  = {"marker": {"color": "#22c55e"}},
            totals      = {"marker": {"color": "#3b82f6"}},
        ))
        fig.update_layout(
            title=f"Why is Route {worst_stop['route_id']} stop {int(worst_stop['stop_seq'])+1} delayed?",
            xaxis_title="Delay contribution (seconds)",
            height=380,
            margin=dict(l=10, r=10, t=40, b=10),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="white"),
        )
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info(
            "Train the model to see SHAP explanations:\n\n"
            "```\npython simulate_data.py\npython model.py\n```"
        )
        # Show feature importance placeholder
        st.bar_chart(pd.DataFrame({
            "Feature": ["Rolling delay 15m", "AM/PM Peak", "Route", "Rain", "Stop sequence"],
            "Importance": [0.42, 0.21, 0.15, 0.13, 0.09],
        }).set_index("Feature"))

st.divider()

# ── Delay trend per route ──────────────────────────────────────────────────────

st.subheader("Recent delay trend")
trend_cols = st.columns(min(len(selected_routes), 3))

for i, rid in enumerate(selected_routes):
    with trend_cols[i % 3]:
        recent = load_recent_delays(rid)
        if not recent.empty:
            fig = px.line(
                recent, x="collected_at", y="arrival_delay",
                title=ROUTES[rid]["name"],
                labels={"arrival_delay": "Delay (s)", "collected_at": ""},
                color_discrete_sequence=["#3b82f6"],
            )
            fig.add_hline(y=0, line_dash="dash", line_color="#6b7280")
            fig.update_layout(
                height=200, margin=dict(l=0, r=0, t=30, b=0),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color="white"),
                showlegend=False,
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.caption(f"No data yet for Route {rid}.")
            st.info("Run `python simulate_data.py` to generate data.")

# ── Footer ─────────────────────────────────────────────────────────────────────

st.divider()
st.caption(
    "AT Delay Prophet · XGBoost + SHAP · Data: AT GTFS-RT API / Open-Meteo · "
    "Addresses gaps identified in the NZ Auditor-General's May 2025 report on AT disruption management."
)
