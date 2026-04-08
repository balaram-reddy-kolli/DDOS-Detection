"""
Streamlit Frontend for DDoS Detection & Severity Prediction System.

Pages:
    1. Dashboard — overview + model info
    2. Single Prediction — manual feature entry
    3. Batch Prediction — CSV upload
    4. Analytics — distribution charts & model comparison

Run:  streamlit run frontend/app.py
"""

import io
import json
from typing import Any, Dict, List, Optional

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

API_BASE = "http://localhost:8000"

SEVERITY_COLORS = {
    "Critical": "#d32f2f",
    "High": "#f57c00",
    "Medium": "#fbc02d",
    "Low": "#388e3c",
}


# ---------------------------------------------------------------------------
# API helpers
# ---------------------------------------------------------------------------

def api_get(path: str) -> Optional[Dict]:
    try:
        r = requests.get(f"{API_BASE}{path}", timeout=10)
        r.raise_for_status()
        return r.json()
    except Exception as e:
        st.error(f"API error: {e}")
        return None


def api_post_json(path: str, payload: Dict) -> Optional[Dict]:
    try:
        r = requests.post(f"{API_BASE}{path}", json=payload, timeout=60)
        r.raise_for_status()
        return r.json()
    except Exception as e:
        st.error(f"API error: {e}")
        return None


def api_post_file(path: str, file_bytes: bytes, filename: str) -> Optional[Dict]:
    try:
        r = requests.post(
            f"{API_BASE}{path}",
            files={"file": (filename, file_bytes, "text/csv")},
            timeout=600,
        )
        r.raise_for_status()
        return r.json()
    except Exception as e:
        st.error(f"API error: {e}")
        return None


# ---------------------------------------------------------------------------
# Page: Dashboard
# ---------------------------------------------------------------------------

def page_dashboard():
    st.title("DDoS Detection & Severity Prediction")
    st.markdown(
        "An end-to-end intelligent system for **multi-model DDoS detection** "
        "and **GenAI-based severity assessment** on the CIC-DDoS2019 dataset."
    )

    # Health check
    health = api_get("/health")
    if health:
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Status", health["status"].upper())
        col2.metric("Models Loaded", len(health["models_loaded"]))
        col3.metric("Features", health["n_features"])
        col4.metric("GenAI", "LLM" if health["genai_available"] else "LLM")

        st.subheader("Loaded Models")
        model_names = {
            "rf": "Random Forest",
            "xgb": "XGBoost",
            "lstm": "LSTM (BiLSTM)",
            "tft": "Temporal Fusion Transformer",
        }
        cols = st.columns(len(health["models_loaded"]))
        for i, m in enumerate(health["models_loaded"]):
            cols[i].success(model_names.get(m, m))
    else:
        st.warning(
            "Could not connect to backend API. "
            "Make sure the FastAPI server is running on `localhost:8000`."
        )

    st.divider()

    # Architecture diagram
    st.subheader("System Architecture")
    st.markdown(
        """
        ```
        User Input
             ↓
        Streamlit Frontend
             ↓
        FastAPI Backend
             ↓
        Preprocessing Pipeline (scaler, feature alignment)
             ↓
        ML / DL Models (RF, XGBoost, LSTM, TFT)
             ↓
        Ensemble Voting → Final Prediction
             ↓
        GenAI Severity Module (OpenAI / Gemini / Rule-based)
             ↓
        Prediction + Severity Response
             ↓
        Frontend Visualization
        ```
        """
    )

    st.divider()
    st.subheader("Model Overview")
    model_table = pd.DataFrame(
        {
            "Model": ["Random Forest", "XGBoost", "LSTM (Bidirectional)", "TFT"],
            "Type": ["Ensemble", "Gradient Boosting", "Deep Learning (RNN)", "Deep Learning (Transformer)"],
            "Input": ["Tabular", "Tabular", "Sequence (window=10)", "Sequence (window=10)"],
            "Strengths": [
                "Robust, interpretable, fast",
                "High accuracy, handles imbalance",
                "Captures temporal patterns",
                "Attention-based temporal modeling",
            ],
        }
    )
    st.table(model_table)


# ---------------------------------------------------------------------------
# Page: Single Prediction
# ---------------------------------------------------------------------------

def page_single_prediction():
    st.title("Single Prediction")
    st.markdown("Enter network traffic feature values manually, paste CSV, or upload a single-row CSV file.")

    # Get feature names from API
    models_info = api_get("/models")
    if not models_info:
        st.warning("Backend not available.")
        return

    feature_names = models_info["feature_names"]

    # Tabs: manual / CSV paste / CSV upload / example
    tab_manual, tab_csv_paste, tab_csv_upload, tab_example = st.tabs(
        ["Manual Entry", "Paste CSV", "Upload CSV", "Example Values"]
    )

    # ------------------------------------------------------------------
    # Realistic examples derived from CIC-DDoS2019 dataset statistics
    # ------------------------------------------------------------------
    EXAMPLE_ATTACK = {
        "Protocol": 17.0, "Flow Duration": 108509.0,
        "Total Fwd Packets": 4.0, "Total Backward Packets": 0.0,
        "Fwd Packets Length Total": 1438.0, "Bwd Packets Length Total": 0.0,
        "Fwd Packet Length Max": 389.0, "Fwd Packet Length Min": 330.0,
        "Fwd Packet Length Mean": 349.5, "Fwd Packet Length Std": 34.063667,
        "Bwd Packet Length Max": 0.0, "Bwd Packet Length Min": 0.0,
        "Bwd Packet Length Mean": 0.0, "Bwd Packet Length Std": 0.0,
        "Flow Bytes/s": 13058.83, "Flow Packets/s": 36.879616,
        "Flow IAT Mean": 36153.668, "Flow IAT Std": 60983.777,
        "Flow IAT Max": 108449.5, "Flow IAT Min": 1.0,
        "Fwd IAT Total": 108508.5, "Fwd IAT Mean": 36153.668,
        "Fwd IAT Std": 60983.777, "Fwd IAT Max": 108449.0, "Fwd IAT Min": 1.0,
        "Bwd IAT Total": 0.0, "Bwd IAT Mean": 0.0,
        "Bwd IAT Std": 0.0, "Bwd IAT Max": 0.0, "Bwd IAT Min": 0.0,
        "Fwd PSH Flags": 0.0, "Bwd PSH Flags": 0.0,
        "Fwd URG Flags": 0.0, "Bwd URG Flags": 0.0,
        "Fwd Header Length": 64.0, "Bwd Header Length": 0.0,
        "Fwd Packets/s": 36.879616, "Bwd Packets/s": 0.0,
        "Packet Length Min": 330.0, "Packet Length Max": 389.0,
        "Packet Length Mean": 345.6, "Packet Length Std": 32.31563,
        "Packet Length Variance": 1044.3,
        "FIN Flag Count": 0.0, "SYN Flag Count": 0.0,
        "RST Flag Count": 0.0, "PSH Flag Count": 0.0,
        "ACK Flag Count": 0.0, "URG Flag Count": 0.0,
        "CWE Flag Count": 0.0, "ECE Flag Count": 0.0,
        "Down/Up Ratio": 0.0, "Avg Packet Size": 432.0,
        "Avg Fwd Segment Size": 349.5, "Avg Bwd Segment Size": 0.0,
        "Fwd Avg Bytes/Bulk": 0.0, "Fwd Avg Packets/Bulk": 0.0,
        "Fwd Avg Bulk Rate": 0.0, "Bwd Avg Bytes/Bulk": 0.0,
        "Bwd Avg Packets/Bulk": 0.0, "Bwd Avg Bulk Rate": 0.0,
        "Subflow Fwd Packets": 4.0, "Subflow Fwd Bytes": 1438.0,
        "Subflow Bwd Packets": 0.0, "Subflow Bwd Bytes": 0.0,
        "Init Fwd Win Bytes": -1.0, "Init Bwd Win Bytes": -1.0,
        "Fwd Act Data Packets": 3.0, "Fwd Seg Size Min": 8.0,
        "Active Mean": 0.0, "Active Std": 0.0,
        "Active Max": 0.0, "Active Min": 0.0,
        "Idle Mean": 0.0, "Idle Std": 0.0,
        "Idle Max": 0.0, "Idle Min": 0.0,
    }

    EXAMPLE_BENIGN = {
        "Protocol": 6.0, "Flow Duration": 21504.0,
        "Total Fwd Packets": 2.0, "Total Backward Packets": 2.0,
        "Fwd Packets Length Total": 70.0, "Bwd Packets Length Total": 96.0,
        "Fwd Packet Length Max": 35.0, "Fwd Packet Length Min": 1.0,
        "Fwd Packet Length Mean": 31.0, "Fwd Packet Length Std": 0.0,
        "Bwd Packet Length Max": 47.0, "Bwd Packet Length Min": 0.0,
        "Bwd Packet Length Mean": 46.0, "Bwd Packet Length Std": 0.0,
        "Flow Bytes/s": 5598.2905, "Flow Packets/s": 189.79834,
        "Flow IAT Mean": 7009.6665, "Flow IAT Std": 12071.528,
        "Flow IAT Max": 21406.0, "Flow IAT Min": 2.0,
        "Fwd IAT Total": 3.0, "Fwd IAT Mean": 3.0,
        "Fwd IAT Std": 0.0, "Fwd IAT Max": 3.0, "Fwd IAT Min": 1.0,
        "Bwd IAT Total": 3.0, "Bwd IAT Mean": 3.0,
        "Bwd IAT Std": 0.0, "Bwd IAT Max": 3.0, "Bwd IAT Min": 1.0,
        "Fwd PSH Flags": 0.0, "Bwd PSH Flags": 0.0,
        "Fwd URG Flags": 0.0, "Bwd URG Flags": 0.0,
        "Fwd Header Length": 40.0, "Bwd Header Length": 40.0,
        "Fwd Packets/s": 94.90817, "Bwd Packets/s": 44.23311,
        "Packet Length Min": 0.0, "Packet Length Max": 52.0,
        "Packet Length Mean": 40.4, "Packet Length Std": 15.336231,
        "Packet Length Variance": 235.2,
        "FIN Flag Count": 0.0, "SYN Flag Count": 0.0,
        "RST Flag Count": 0.0, "PSH Flag Count": 0.0,
        "ACK Flag Count": 0.0, "URG Flag Count": 0.0,
        "CWE Flag Count": 0.0, "ECE Flag Count": 0.0,
        "Down/Up Ratio": 1.0, "Avg Packet Size": 48.0,
        "Avg Fwd Segment Size": 31.0, "Avg Bwd Segment Size": 46.0,
        "Fwd Avg Bytes/Bulk": 0.0, "Fwd Avg Packets/Bulk": 0.0,
        "Fwd Avg Bulk Rate": 0.0, "Bwd Avg Bytes/Bulk": 0.0,
        "Bwd Avg Packets/Bulk": 0.0, "Bwd Avg Bulk Rate": 0.0,
        "Subflow Fwd Packets": 2.0, "Subflow Fwd Bytes": 70.0,
        "Subflow Bwd Packets": 2.0, "Subflow Bwd Bytes": 96.0,
        "Init Fwd Win Bytes": 253.0, "Init Bwd Win Bytes": -1.0,
        "Fwd Act Data Packets": 1.0, "Fwd Seg Size Min": 20.0,
        "Active Mean": 0.0, "Active Std": 0.0,
        "Active Max": 0.0, "Active Min": 0.0,
        "Idle Mean": 0.0, "Idle Std": 0.0,
        "Idle Max": 0.0, "Idle Min": 0.0,
    }

    def _load_example(example_dict: dict, example_type: str):
        """Set example features and write values directly into widget keys."""
        st.session_state["example_features"] = example_dict
        st.session_state["example_type"] = example_type
        # Write values directly into widget keys so Streamlit picks them up
        for i, fn in enumerate(feature_names):
            st.session_state[f"feat_{i}"] = example_dict.get(fn, 0.0)

    with tab_example:
        st.info("Click below to load example feature vectors derived from the CIC-DDoS2019 dataset.")
        col1, col2 = st.columns(2)
        if col1.button("Load Attack Example", type="primary", use_container_width=True):
            _load_example(EXAMPLE_ATTACK, "attack")
            st.rerun()
        if col2.button("Load Benign Example", type="primary", use_container_width=True):
            _load_example(EXAMPLE_BENIGN, "benign")
            st.rerun()

    with tab_csv_paste:
        st.markdown(
            "Paste a CSV snippet below (header row + one data row).  \n"
            "The header must match the feature names used by the model."
        )
        csv_text = st.text_area(
            "CSV content",
            height=150,
            placeholder="Protocol,Flow Duration,Total Fwd Packets,...\n6,100000,500,...",
            key="csv_paste_area",
        )
        if st.button("Load from pasted CSV", type="primary", use_container_width=True, key="btn_paste"):
            if csv_text.strip():
                try:
                    df = pd.read_csv(io.StringIO(csv_text.strip()))
                    if len(df) == 0:
                        st.error("CSV has no data rows.")
                    else:
                        if len(df) > 1:
                            st.warning("Multiple rows detected — using the first row only.")
                        row = df.iloc[0]
                        parsed = {}
                        for fn in feature_names:
                            if fn in row.index:
                                val = row[fn]
                                parsed[fn] = float(val) if pd.notna(val) else 0.0
                            else:
                                parsed[fn] = 0.0
                        matched = sum(1 for fn in feature_names if fn in row.index)
                        _load_example(parsed, "csv_paste")
                        st.success(f"Loaded {matched}/{len(feature_names)} features from pasted CSV.")
                        st.rerun()
                except Exception as e:
                    st.error(f"Failed to parse CSV: {e}")
            else:
                st.warning("Paste CSV content above first.")

    with tab_csv_upload:
        st.markdown("Upload a CSV file with a header row and one data row.")
        uploaded = st.file_uploader("Upload single-row CSV", type=["csv"], key="single_csv_upload")
        if uploaded is not None:
            if st.button("Load from uploaded CSV", type="primary", use_container_width=True, key="btn_upload"):
                try:
                    df = pd.read_csv(uploaded)
                    if len(df) == 0:
                        st.error("CSV has no data rows.")
                    else:
                        if len(df) > 1:
                            st.warning("Multiple rows detected — using the first row only.")
                        row = df.iloc[0]
                        parsed = {}
                        for fn in feature_names:
                            if fn in row.index:
                                val = row[fn]
                                parsed[fn] = float(val) if pd.notna(val) else 0.0
                            else:
                                parsed[fn] = 0.0
                        matched = sum(1 for fn in feature_names if fn in row.index)
                        _load_example(parsed, "csv_upload")
                        st.success(f"Loaded {matched}/{len(feature_names)} features from CSV file.")
                        st.rerun()
                except Exception as e:
                    st.error(f"Failed to parse CSV: {e}")

    with tab_manual:
        st.markdown(f"**{len(feature_names)} features** – fill in values below (defaults to 0).")

    # Feature input form
    features: Dict[str, float] = {}
    example = st.session_state.get("example_features", {})

    with st.form("feature_form"):
        n_cols = 3
        cols = st.columns(n_cols)
        for i, fn in enumerate(feature_names):
            default = example.get(fn, 0.0)
            features[fn] = cols[i % n_cols].number_input(
                fn, value=default, format="%.4f", key=f"feat_{i}"
            )
        submitted = st.form_submit_button("Predict", type="primary", use_container_width=True)

    if submitted:
        with st.spinner("Running inference..."):
            result = api_post_json("/predict", {"features": features})

        if result:
            st.divider()
            _render_single_result(result, models_info, features=features)


def _render_single_result(result: Dict, models_info: Dict,
                          features: Optional[Dict[str, float]] = None):
    """Render prediction result cards with enhanced analytics."""
    is_attack = result["final_prediction"] == 1
    label = result["label"]
    conf = result["confidence"]

    # ── Main Result Banner ──────────────────────────────────────────────
    if is_attack:
        st.error(f"### 🚨 ATTACK DETECTED — Confidence: {conf:.1%}")
    else:
        st.success(f"### ✅ BENIGN TRAFFIC — Confidence: {1 - conf:.1%}")

    # ── Summary Metrics Row ─────────────────────────────────────────────
    det = result.get("severity_details", {})
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Classification", label)
    m2.metric("Ensemble Confidence", f"{conf:.1%}")
    m3.metric("Severity", result.get("severity", "N/A"))
    m4.metric("Risk Score", f"{det.get('risk_score', 0):.2f}" if det.get("risk_score") else "N/A")

    # ── Tabbed Detail Sections ──────────────────────────────────────────
    tab_models, tab_analysis, tab_deep = st.tabs([
        "📊 Model Details & Charts",
        "🔍 Attack Analysis",
        "🤖 Deep AI Analysis (LLM)",
    ])

    # ================================================================
    # TAB 1: Model Details & Charts
    # ================================================================
    with tab_models:
        # Per-model predictions
        st.subheader("Per-Model Predictions")
        model_labels = {
            "rf": "Random Forest",
            "xgb": "XGBoost",
            "lstm": "LSTM (BiLSTM)",
            "tft": "TFT (Transformer)",
        }
        cols = st.columns(4)
        for i, (key, name) in enumerate(model_labels.items()):
            pred = result.get(f"{key}_prediction")
            c = result.get(f"{key}_confidence")
            with cols[i]:
                if pred is not None:
                    icon = "🔴" if pred == 1 else "🟢"
                    pred_label = "Attack" if pred == 1 else "Benign"
                    conf_str = f"{c:.2%}" if c is not None else "N/A"
                    st.markdown(
                        f"<div style='padding:12px; border-radius:8px; "
                        f"background:{'#ffebee' if pred == 1 else '#e8f5e9'}; "
                        f"text-align:center; border:1px solid {'#ef9a9a' if pred == 1 else '#a5d6a7'}'>"
                        f"<h4 style='margin:0'>{icon} {name}</h4>"
                        f"<p style='font-size:1.2em; margin:4px 0'><b>{pred_label}</b></p>"
                        f"<p style='margin:0; color:#666'>Confidence: {conf_str}</p>"
                        f"</div>",
                        unsafe_allow_html=True,
                    )
                else:
                    st.markdown(
                        f"<div style='padding:12px; border-radius:8px; "
                        f"background:#f5f5f5; text-align:center; border:1px solid #e0e0e0'>"
                        f"<h4 style='margin:0'>⬜ {name}</h4>"
                        f"<p style='margin:4px 0; color:#999'>Not Available</p>"
                        f"</div>",
                        unsafe_allow_html=True,
                    )

        st.divider()

        # Model confidence comparison chart
        col_gauge, col_bar = st.columns(2)

        with col_gauge:
            st.subheader("Confidence Meter")
            fig = go.Figure(go.Indicator(
                mode="gauge+number",
                value=conf * 100,
                title={"text": "Attack Probability (%)"},
                gauge={
                    "axis": {"range": [0, 100]},
                    "bar": {"color": "#d32f2f" if is_attack else "#388e3c"},
                    "steps": [
                        {"range": [0, 30], "color": "#c8e6c9"},
                        {"range": [30, 70], "color": "#fff9c4"},
                        {"range": [70, 100], "color": "#ffcdd2"},
                    ],
                },
            ))
            fig.update_layout(height=300, margin=dict(t=60, b=20))
            st.plotly_chart(fig, use_container_width=True)

        with col_bar:
            st.subheader("Per-Model Confidence")
            model_names_list = []
            model_confs = []
            model_colors = []
            for key, name in model_labels.items():
                c = result.get(f"{key}_confidence")
                pred = result.get(f"{key}_prediction")
                if c is not None:
                    model_names_list.append(name)
                    model_confs.append(c * 100)
                    model_colors.append("#d32f2f" if pred == 1 else "#388e3c")
            if model_names_list:
                fig_bar = go.Figure(go.Bar(
                    x=model_names_list, y=model_confs,
                    marker_color=model_colors,
                    text=[f"{v:.1f}%" for v in model_confs],
                    textposition="auto",
                ))
                fig_bar.update_layout(
                    yaxis_title="Confidence (%)", yaxis_range=[0, 100],
                    height=300, margin=dict(t=20, b=20),
                )
                st.plotly_chart(fig_bar, use_container_width=True)

        # Model agreement analysis
        st.subheader("Model Agreement Analysis")
        preds_available = []
        for key in model_labels:
            p = result.get(f"{key}_prediction")
            if p is not None:
                preds_available.append((model_labels[key], p))
        if preds_available:
            n_models = len(preds_available)
            n_attack = sum(1 for _, p in preds_available if p == 1)
            n_benign = n_models - n_attack
            agreement = max(n_attack, n_benign) / n_models

            ag_col1, ag_col2, ag_col3 = st.columns(3)
            ag_col1.metric("Models Agreeing on Attack", f"{n_attack}/{n_models}")
            ag_col2.metric("Models Agreeing on Benign", f"{n_benign}/{n_models}")
            ag_col3.metric("Agreement Rate", f"{agreement:.0%}")

            if agreement == 1.0:
                st.success("✅ **Full Consensus** — All models agree on the classification.")
            elif agreement >= 0.75:
                st.info("📊 **Strong Agreement** — Most models concur on the classification.")
            else:
                st.warning("⚠️ **Split Decision** — Models disagree. Review individual model outputs.")

            # Agreement pie
            fig_agree = px.pie(
                names=["Attack Votes", "Benign Votes"],
                values=[n_attack, n_benign],
                color_discrete_sequence=["#d32f2f", "#388e3c"],
                title="Model Voting Distribution",
            )
            fig_agree.update_layout(height=250, margin=dict(t=40, b=20))
            st.plotly_chart(fig_agree, use_container_width=True)

        # Feature importance / deviation chart (if features provided)
        if features:
            st.divider()
            st.subheader("Top Feature Values")
            feat_df = pd.DataFrame([
                {"Feature": k, "Value": v, "Abs Value": abs(v)}
                for k, v in features.items()
            ]).sort_values("Abs Value", ascending=False).head(15)

            fig_feat = px.bar(
                feat_df, x="Value", y="Feature", orientation="h",
                color="Value",
                color_continuous_scale=["#388e3c", "#fbc02d", "#d32f2f"],
                title="Top 15 Features by Magnitude",
            )
            fig_feat.update_layout(height=450, yaxis=dict(autorange="reversed"),
                                   margin=dict(l=10, r=10))
            st.plotly_chart(fig_feat, use_container_width=True)

            # Radar chart of key traffic categories
            st.subheader("Traffic Pattern Profile")
            _render_traffic_radar(features)

    # ================================================================
    # TAB 2: Attack Analysis (Severity)
    # ================================================================
    with tab_analysis:
        st.subheader("Severity Assessment")
        if result.get("severity"):
            sev = result["severity"]
            badge_color = SEVERITY_COLORS.get(sev, "#888")
            source_label = det.get("source", "N/A")
            source_map = {
                "genai": "🤖 LLM (GenAI)",
                "cache": "💾 Cached LLM",
                "rule_based": "📐 Rule-Based",
                "error_fallback": "⚠️ Error Fallback",
            }
            source_display = source_map.get(source_label, str(source_label))
            st.markdown(
                f"<div style='padding:20px; border-radius:12px; "
                f"background-color:{badge_color}15; border-left:6px solid {badge_color}; "
                f"margin-bottom:20px'>"
                f"<h2 style='color:{badge_color}; margin:0 0 10px 0'>⚠️ {sev} Severity</h2>"
                f"<table style='width:100%; border-collapse:collapse'>"
                f"<tr><td style='padding:8px; font-weight:bold; width:140px'>Attack Type</td>"
                f"<td style='padding:8px'>{det.get('attack_type', 'N/A')}</td></tr>"
                f"<tr><td style='padding:8px; font-weight:bold'>Risk Score</td>"
                f"<td style='padding:8px'>{det.get('risk_score', 'N/A')}</td></tr>"
                f"<tr><td style='padding:8px; font-weight:bold'>Explanation</td>"
                f"<td style='padding:8px'>{det.get('explanation', 'N/A')}</td></tr>"
                f"<tr><td style='padding:8px; font-weight:bold'>Mitigation</td>"
                f"<td style='padding:8px'>{det.get('mitigation', 'N/A')}</td></tr>"
                f"<tr><td style='padding:8px; font-weight:bold'>Source</td>"
                f"<td style='padding:8px'>{source_display}</td></tr>"
                f"</table></div>",
                unsafe_allow_html=True,
            )

            # Risk score gauge
            risk_score = det.get("risk_score", 0)
            if isinstance(risk_score, (int, float)):
                fig_risk = go.Figure(go.Indicator(
                    mode="gauge+number+delta",
                    value=risk_score,
                    title={"text": "Risk Score"},
                    gauge={
                        "axis": {"range": [0, 1]},
                        "bar": {"color": badge_color},
                        "steps": [
                            {"range": [0, 0.35], "color": "#c8e6c9"},
                            {"range": [0.35, 0.60], "color": "#fff9c4"},
                            {"range": [0.60, 0.80], "color": "#ffe0b2"},
                            {"range": [0.80, 1.0], "color": "#ffcdd2"},
                        ],
                        "threshold": {
                            "line": {"color": "red", "width": 4},
                            "thickness": 0.75, "value": 0.8,
                        },
                    },
                ))
                fig_risk.update_layout(height=250, margin=dict(t=60, b=20))
                st.plotly_chart(fig_risk, use_container_width=True)

        elif is_attack:
            st.warning("Severity assessment unavailable — severity predictor not loaded.")
        else:
            st.info("No severity assessment needed — traffic classified as benign.")

        # Attack classification summary
        if is_attack:
            st.divider()
            st.subheader("Classification Summary")
            summary_data = {
                "Metric": ["Final Verdict", "Ensemble Confidence",
                           "Severity Level", "Attack Type", "Risk Score"],
                "Value": [
                    label, f"{conf:.2%}",
                    result.get("severity", "N/A"),
                    det.get("attack_type", "N/A"),
                    f"{det.get('risk_score', 'N/A')}",
                ],
            }
            st.table(pd.DataFrame(summary_data))

    # ================================================================
    # TAB 3: Deep AI Analysis (LLM-powered)
    # ================================================================
    with tab_deep:
        st.subheader("🤖 Deep AI-Powered Attack Analysis")
        if is_attack:
            st.markdown(
                "Click below to trigger a **comprehensive AI analysis** of this detected attack. "
                "The analysis uses an LLM to examine the feature patterns and provide detailed "
                "threat intelligence, MITRE ATT&CK mapping, and an incident response playbook."
            )

            if st.button("🔬 Run Deep AI Analysis", type="primary",
                         use_container_width=True, key="btn_deep_analysis"):
                if features is None:
                    st.error("Feature data not available for deep analysis.")
                else:
                    with st.spinner("🧠 AI is analyzing the attack patterns... This may take a moment."):
                        analysis = api_post_json("/analyze", {
                            "features": features,
                            "prediction_result": result,
                        })
                    if analysis:
                        st.session_state["deep_analysis"] = analysis

            # Render stored analysis
            if "deep_analysis" in st.session_state:
                _render_deep_analysis(st.session_state["deep_analysis"])
        else:
            st.info(
                "Deep analysis is available only for detected attacks. "
                "The current traffic was classified as benign."
            )

    # ── Download Section ────────────────────────────────────────────────
    st.divider()
    det = result.get("severity_details") or {}
    row = {
        "Final Prediction": result.get("label", ""),
        "Confidence": f"{result.get('confidence', 0):.4f}",
        "RF Prediction": "Attack" if result.get("rf_prediction") == 1 else "Benign" if result.get("rf_prediction") is not None else "N/A",
        "RF Confidence": f"{result['rf_confidence']:.4f}" if result.get("rf_confidence") is not None else "N/A",
        "XGBoost Prediction": "Attack" if result.get("xgb_prediction") == 1 else "Benign" if result.get("xgb_prediction") is not None else "N/A",
        "XGBoost Confidence": f"{result['xgb_confidence']:.4f}" if result.get("xgb_confidence") is not None else "N/A",
        "LSTM Prediction": "Attack" if result.get("lstm_prediction") == 1 else "Benign" if result.get("lstm_prediction") is not None else "N/A",
        "LSTM Confidence": f"{result['lstm_confidence']:.4f}" if result.get("lstm_confidence") is not None else "N/A",
        "TFT Prediction": "Attack" if result.get("tft_prediction") == 1 else "Benign" if result.get("tft_prediction") is not None else "N/A",
        "TFT Confidence": f"{result['tft_confidence']:.4f}" if result.get("tft_confidence") is not None else "N/A",
        "Severity": result.get("severity", "N/A"),
        "Attack Type": det.get("attack_type", "N/A"),
        "Risk Score": det.get("risk_score", "N/A"),
        "Explanation": det.get("explanation", "N/A"),
        "Mitigation": det.get("mitigation", "N/A"),
        "Source": det.get("source", "N/A"),
    }
    csv_bytes = pd.DataFrame([row]).to_csv(index=False).encode()
    st.download_button(
        "📥 Download Result as CSV",
        csv_bytes,
        file_name="ddos_single_prediction.csv",
        mime="text/csv",
        use_container_width=True,
    )


def _render_traffic_radar(features: Dict[str, float]):
    """Render a radar chart of aggregated traffic pattern categories."""
    categories = {
        "Packet Volume": ["Total Fwd Packets", "Total Backward Packets",
                          "Subflow Fwd Packets", "Subflow Bwd Packets"],
        "Packet Size": ["Fwd Packet Length Mean", "Bwd Packet Length Mean",
                        "Avg Packet Size", "Packet Length Mean"],
        "Flow Rate": ["Flow Bytes/s", "Flow Packets/s",
                      "Fwd Packets/s", "Bwd Packets/s"],
        "Timing": ["Flow Duration", "Flow IAT Mean", "Fwd IAT Mean", "Bwd IAT Mean"],
        "Flags": ["SYN Flag Count", "FIN Flag Count", "PSH Flag Count",
                  "ACK Flag Count", "RST Flag Count"],
        "Header": ["Fwd Header Length", "Bwd Header Length",
                   "Fwd Seg Size Min", "Init Fwd Win Bytes"],
    }
    cat_names = []
    cat_values = []
    for cat, feat_list in categories.items():
        vals = [abs(features.get(f, 0)) for f in feat_list]
        avg = sum(vals) / max(len(vals), 1)
        cat_names.append(cat)
        cat_values.append(avg)

    # Normalize to 0-1 range for radar
    max_val = max(cat_values) if max(cat_values) > 0 else 1
    cat_normed = [v / max_val for v in cat_values]

    fig = go.Figure(go.Scatterpolar(
        r=cat_normed + [cat_normed[0]],  # close the polygon
        theta=cat_names + [cat_names[0]],
        fill="toself",
        fillcolor="rgba(211, 47, 47, 0.2)",
        line=dict(color="#d32f2f", width=2),
        name="Traffic Profile",
    ))
    fig.update_layout(
        polar=dict(radialaxis=dict(visible=True, range=[0, 1])),
        height=350, margin=dict(t=30, b=30),
        showlegend=False,
    )
    st.plotly_chart(fig, use_container_width=True)


def _render_deep_analysis(analysis: Dict):
    """Render the deep LLM analysis results in organized expandable sections."""
    source = analysis.get("source", "unknown")
    source_map = {
        "genai": "🤖 LLM (GenAI)",
        "cache": "💾 Cached LLM",
        "rule_based": "📐 Rule-Based Engine",
    }
    source_badge = source_map.get(source, f"📦 {source}")
    st.caption(f"Analysis Source: {source_badge}")

    # Executive Summary (always visible)
    exec_summary = analysis.get("executive_summary", "")
    if exec_summary:
        st.markdown(
            f"<div style='padding:16px; border-radius:10px; background:#e3f2fd; "
            f"border-left:5px solid #1976d2; margin:12px 0'>"
            f"<h4 style='margin:0 0 8px 0; color:#1565c0'>📋 Executive Summary</h4>"
            f"<p style='margin:0; font-size:1.05em'>{exec_summary}</p></div>",
            unsafe_allow_html=True,
        )

    st.divider()

    # Two-column layout for attack profile and vector
    col1, col2 = st.columns(2)
    with col1:
        with st.expander("🎯 Attack Profile", expanded=True):
            st.markdown(analysis.get("attack_profile", "N/A"))
    with col2:
        with st.expander("🔗 Attack Vector", expanded=True):
            st.markdown(analysis.get("attack_vector", "N/A"))

    # MITRE ATT&CK Mapping
    with st.expander("🗺️ MITRE ATT&CK Mapping", expanded=True):
        mitre_col1, mitre_col2 = st.columns(2)
        with mitre_col1:
            st.markdown("**Tactics:**")
            tactics = analysis.get("mitre_tactics", [])
            for t in tactics:
                st.markdown(f"- 🏷️ {t}")
            if not tactics:
                st.markdown("_No tactics identified._")
        with mitre_col2:
            st.markdown("**Techniques:**")
            techniques = analysis.get("mitre_techniques", [])
            for t in techniques:
                st.markdown(f"- ⚙️ {t}")
            if not techniques:
                st.markdown("_No techniques identified._")

    # Traffic Anomalies
    with st.expander("📡 Traffic Anomalies Detected", expanded=True):
        anomalies = analysis.get("traffic_anomalies", [])
        if anomalies:
            for i, a in enumerate(anomalies, 1):
                st.markdown(f"**{i}.** {a}")
        else:
            st.markdown("_No specific anomalies identified._")

    # Two-column: Impact & Intensity
    col3, col4 = st.columns(2)
    with col3:
        with st.expander("💥 Network Impact", expanded=True):
            st.markdown(analysis.get("network_impact", "N/A"))
    with col4:
        with st.expander("📈 Estimated Intensity", expanded=True):
            intensity = analysis.get("estimated_intensity", "Unknown")
            intensity_colors = {
                "Low": "#388e3c", "Medium": "#fbc02d",
                "High": "#f57c00", "Extreme": "#d32f2f",
            }
            ic = intensity_colors.get(intensity, "#888")
            st.markdown(
                f"<span style='font-size:1.5em; color:{ic}; font-weight:bold'>"
                f"{'🟢' if intensity == 'Low' else '🟡' if intensity == 'Medium' else '🟠' if intensity == 'High' else '🔴'} "
                f"{intensity}</span>",
                unsafe_allow_html=True,
            )
            st.markdown(f"**Kill Chain Phase:** {analysis.get('kill_chain_phase', 'N/A')}")

    # Response Playbook
    with st.expander("📘 Incident Response Playbook", expanded=True):
        playbook = analysis.get("response_playbook", [])
        if playbook:
            for step in playbook:
                st.markdown(f"- ✅ {step}")
        else:
            st.markdown("_No playbook steps available._")

    # IOC & Historical Context
    col5, col6 = st.columns(2)
    with col5:
        with st.expander("🔍 IOC Indicators", expanded=False):
            iocs = analysis.get("ioc_indicators", [])
            if iocs:
                for ioc in iocs:
                    st.markdown(f"- 🚩 {ioc}")
            else:
                st.markdown("_No IOCs identified._")
    with col6:
        with st.expander("📚 Historical Context", expanded=False):
            st.markdown(analysis.get("historical_context", "N/A"))

    # Risk Timeline & Confidence
    with st.expander("⏱️ Risk Timeline", expanded=False):
        st.markdown(analysis.get("risk_timeline", "N/A"))

    with st.expander("🎯 Analysis Confidence", expanded=False):
        st.markdown(analysis.get("confidence_assessment", "N/A"))


# ---------------------------------------------------------------------------
# Page: Batch Prediction
# ---------------------------------------------------------------------------

def page_batch_prediction():
    st.title("Batch Prediction")
    st.markdown("Upload a CSV file containing network traffic features.")

    uploaded = st.file_uploader("Upload CSV", type=["csv"])
    if uploaded is not None:
        # Preview
        df_preview = pd.read_csv(io.BytesIO(uploaded.getvalue()), nrows=5)
        st.markdown(f"**Preview** ({df_preview.shape[1]} columns)")
        st.dataframe(df_preview, use_container_width=True)

        if st.button("Run Batch Prediction", type="primary", use_container_width=True):
            with st.spinner("Running batch inference..."):
                result = api_post_file("/predict_batch", uploaded.getvalue(), uploaded.name)

            if result:
                st.session_state["batch_result"] = result
                _render_batch_result(result)


def _render_batch_result(result: Dict):
    st.divider()

    # Summary metrics
    col1, col2, col3 = st.columns(3)
    col1.metric("Total Flows", result["total"])
    col2.metric("Attacks", result["attack_count"])
    col3.metric("Benign", result["benign_count"])

    # Pie chart
    fig_pie = px.pie(
        names=["Attack", "Benign"],
        values=[result["attack_count"], result["benign_count"]],
        color_discrete_sequence=["#d32f2f", "#388e3c"],
        title="Attack vs Benign Distribution",
    )
    st.plotly_chart(fig_pie, use_container_width=True)

    # Prediction table
    preds = result["predictions"]
    df = pd.DataFrame(preds)
    if "severity_points" in df.columns:
        df["severity_points"] = pd.to_numeric(df["severity_points"], errors="coerce")

    st.subheader("Prediction Results")
    df_display = df.copy()
    if "severity_text" in df_display.columns:
        df_display["severity_text"] = (
            df_display["severity_text"].fillna("").astype(str).str.slice(0, 120)
        )
    st.dataframe(
        df_display.style.applymap(
            lambda v: "background-color: #ffcdd2" if v == "Attack" else "background-color: #c8e6c9",
            subset=["label"],
        ),
        use_container_width=True,
        height=400,
    )

    # Severity distribution (if present)
    sev_values = [p.get("severity") for p in preds if p.get("severity")]
    if sev_values:
        st.subheader("Severity Distribution")
        sev_df = pd.DataFrame({"severity": sev_values})
        fig_sev = px.histogram(
            sev_df, x="severity",
            category_orders={"severity": ["Critical", "High", "Medium", "Low"]},
            color="severity",
            color_discrete_map=SEVERITY_COLORS,
            title="Severity Levels of Detected Attacks",
        )
        st.plotly_chart(fig_sev, use_container_width=True)

    # Severity points and explanation text (OpenAI/GenAI output)
    if "label" in df.columns:
        attack_df = df[df["label"] == "Attack"].copy()
    else:
        attack_df = df.copy()

    has_points = "severity_points" in attack_df.columns
    has_text = "severity_text" in attack_df.columns
    if has_points:
        attack_df = attack_df[attack_df["severity_points"].notna()]
    if has_text:
        attack_df = attack_df[attack_df["severity_text"].fillna("").astype(str).str.strip() != ""]

    if not attack_df.empty:
        st.subheader("Severity Insights (LLM)")

        analyzed_count = len(attack_df)
        total_attacks = int(result.get("attack_count", analyzed_count))
        avg_points = (
            float(attack_df["severity_points"].mean())
            if "severity_points" in attack_df.columns and analyzed_count > 0
            else None
        )

        m1, m2, m3 = st.columns(3)
        m1.metric("Attacks with Severity Text", analyzed_count)
        m2.metric(
            "Avg Severity Points",
            f"{avg_points:.2f}" if avg_points is not None else "N/A",
        )
        m3.metric("Total Attacks", total_attacks)

        if total_attacks > analyzed_count:
            st.caption(
                f"Detailed OpenAI severity output available for {analyzed_count}/{total_attacks} "
                f"attacks (batch cap applied in backend)."
            )

        if "severity_points" in attack_df.columns:
            top_points_df = attack_df.sort_values("severity_points", ascending=False).head(15)
            fig_points = px.bar(
                top_points_df,
                x="index",
                y="severity_points",
                color="severity" if "severity" in top_points_df.columns else None,
                color_discrete_map=SEVERITY_COLORS,
                title="Top Attack Flows by Severity Points",
                labels={"index": "Flow Index", "severity_points": "Severity Points"},
                hover_data=[c for c in ["attack_type", "severity_text", "severity_source"] if c in top_points_df.columns],
            )
            st.plotly_chart(fig_points, use_container_width=True)

        st.markdown("### Severity Text Samples")
        top_text_df = attack_df.sort_values(
            "severity_points", ascending=False
        ) if "severity_points" in attack_df.columns else attack_df
        for _, row in top_text_df.head(5).iterrows():
            idx = int(row["index"]) if pd.notna(row.get("index")) else "N/A"
            sev = row.get("severity", "Unknown")
            pts = row.get("severity_points")
            attack_type = row.get("attack_type", "Unknown")
            source = row.get("severity_source", "N/A")
            header = f"Flow #{idx} — {sev}"
            if pd.notna(pts):
                header += f" ({float(pts):.2f} points)"
            st.markdown(f"**{header}**")
            st.caption(f"Type: {attack_type} | Source: {source}")
            st.write(str(row.get("severity_text", "")).strip())

    # Download
    csv_bytes = df.to_csv(index=False).encode()
    st.download_button(
        "Download Results CSV",
        csv_bytes,
        file_name="ddos_predictions.csv",
        mime="text/csv",
        use_container_width=True,
    )


# ---------------------------------------------------------------------------
# Page: Analytics
# ---------------------------------------------------------------------------

def page_analytics():
    st.title("Analytics & Visualization")

    if "batch_result" not in st.session_state:
        st.info(
            "Run a **Batch Prediction** first to see analytics here, "
            "or upload a results CSV below."
        )

        uploaded = st.file_uploader("Upload predictions CSV", type=["csv"], key="analytics_csv")
        if uploaded:
            df = pd.read_csv(uploaded)
            _render_analytics(df)
        return

    df = pd.DataFrame(st.session_state["batch_result"]["predictions"])
    _render_analytics(df)


def _render_analytics(df: pd.DataFrame):
    st.subheader("Attack Distribution")

    if "label" in df.columns:
        fig1 = px.pie(
            df, names="label",
            color_discrete_sequence=["#d32f2f", "#388e3c"],
            title="Overall Classification",
        )
        st.plotly_chart(fig1, use_container_width=True)

    if "confidence" in df.columns:
        st.subheader("Confidence Distribution")
        fig2 = px.histogram(
            df, x="confidence", nbins=50,
            color="label" if "label" in df.columns else None,
            color_discrete_map={"Attack": "#d32f2f", "Benign": "#388e3c"},
            title="Prediction Confidence",
        )
        st.plotly_chart(fig2, use_container_width=True)

    # Model comparison (if individual model columns present)
    model_cols = [c for c in df.columns if c.endswith("_prediction") and c != "final_prediction"]
    if model_cols:
        st.subheader("Model Agreement")
        model_names = [c.replace("_prediction", "").upper() for c in model_cols]
        attack_counts = [int((df[c] == 1).sum()) for c in model_cols]
        fig3 = px.bar(
            x=model_names, y=attack_counts,
            labels={"x": "Model", "y": "Attacks Detected"},
            title="Attacks Detected per Model",
            color=model_names,
        )
        st.plotly_chart(fig3, use_container_width=True)

    if "severity" in df.columns:
        sev_df = df[df["severity"].notna()]
        if not sev_df.empty:
            st.subheader("Severity Analysis")

            col1, col2 = st.columns(2)
            with col1:
                fig4 = px.pie(
                    sev_df, names="severity",
                    color="severity",
                    color_discrete_map=SEVERITY_COLORS,
                    title="Severity Distribution",
                    category_orders={"severity": ["Critical", "High", "Medium", "Low"]},
                )
                st.plotly_chart(fig4, use_container_width=True)

            with col2:
                if "confidence" in sev_df.columns:
                    fig5 = px.box(
                        sev_df, x="severity", y="confidence",
                        color="severity",
                        color_discrete_map=SEVERITY_COLORS,
                        category_orders={"severity": ["Critical", "High", "Medium", "Low"]},
                        title="Confidence by Severity",
                    )
                    st.plotly_chart(fig5, use_container_width=True)


# ---------------------------------------------------------------------------
# Page: Simulation & Capture
# ---------------------------------------------------------------------------

def page_simulation():
    st.title("Traffic Simulation & Packet Capture")
    st.markdown(
        "Simulate DDoS attacks against a local victim server, capture traffic, "
        "extract flow features, and run detection — all from this dashboard."
    )

    tab_sim, tab_capture, tab_pipeline = st.tabs([
        "🚀 Attack Simulation",
        "📡 Packet Capture & Flow Extraction",
        "🔄 End-to-End Pipeline",
    ])

    # ================================================================
    # TAB 1: Attack Simulation
    # ================================================================
    with tab_sim:
        st.subheader("HTTP Flood Attack Simulator")
        st.warning(
            "⚠️ **LOCAL TESTING ONLY** — This simulator is designed for controlled "
            "local environments. Never target systems you do not own."
        )

        col1, col2 = st.columns(2)
        with col1:
            target_url = st.text_input(
                "Target URL", value="http://127.0.0.1:8888",
                help="The victim server URL to attack",
            )
            profile = st.selectbox(
                "Attack Profile",
                ["get_flood", "post_flood", "slowloris", "mixed"],
                help="Type of HTTP flood attack to simulate",
            )
            threads = st.slider(
                "Number of Attacker Threads", 1, 100, 10,
                help="Concurrent attacker threads",
            )

        with col2:
            duration = st.slider(
                "Attack Duration (seconds)", 5, 300, 30,
                help="How long the attack runs",
            )
            rate = st.slider(
                "Requests/sec per Thread", 1, 200, 50,
                help="Request rate per attacker thread",
            )
            est_rps = threads * rate
            st.metric("Estimated Total RPS", f"~{est_rps:,}")

        # Profile descriptions
        profile_info = {
            "get_flood": "High-rate GET requests across multiple endpoints",
            "post_flood": "POST flood with random payloads to /api/submit",
            "slowloris": "Slow connection exhaustion attack",
            "mixed": "Mixed GET/POST with varying payloads and burst patterns",
        }
        st.info(f"**{profile}**: {profile_info.get(profile, '')}")

        if st.button("🚀 Launch Attack Simulation", type="primary", use_container_width=True):
            with st.spinner(f"Starting {profile} simulation..."):
                result = api_post_json("/simulate", {
                    "target_url": target_url,
                    "profile": profile,
                    "threads": threads,
                    "duration": duration,
                    "rate_per_thread": rate,
                })
            if result and result.get("status") == "started":
                st.success(
                    f"✅ Simulation started! {threads} threads attacking "
                    f"{target_url} for {duration}s\n\n"
                    f"Monitor the victim server at {target_url}/metrics"
                )
            elif result:
                st.error(f"Simulation failed: {result}")

        st.divider()

        # Victim server status
        st.subheader("Victim Server Status")
        victim_url = target_url.rstrip("/")
        if st.button("Check Victim Server", use_container_width=True):
            try:
                r = requests.get(f"{victim_url}/health", timeout=5)
                if r.ok:
                    data = r.json()
                    col1, col2, col3 = st.columns(3)
                    col1.metric("Status", data.get("status", "unknown").upper())
                    col2.metric("Uptime", f"{data.get('uptime_seconds', 0):.0f}s")
                    col3.metric("Total Requests", f"{data.get('total_requests', 0):,}")
                    st.metric("Current RPS", f"{data.get('requests_per_second', 0):.1f}")
                else:
                    st.error(f"Victim server returned {r.status_code}")
            except Exception as e:
                st.warning(f"Cannot reach victim server at {victim_url}: {e}")

        # Setup instructions
        with st.expander("📋 Setup Instructions"):
            st.markdown(
                """
                **1. Start the Victim Server:**
                ```bash
                cd ddos-system
                python -m simulation.victim_server --port 8888
                ```

                **2. (Optional) Start Wireshark Capture:**
                ```
                Open Wireshark → Select loopback interface → Start capture
                Filter: tcp.port == 8888
                ```

                **3. Launch Attack from this dashboard or CLI:**
                ```bash
                python -m simulation.http_flood --target http://127.0.0.1:8888 \\
                       --threads 50 --duration 60 --rate 100
                ```

                **4. Alternative: Use Locust (Web UI):**
                ```bash
                locust -f simulation/locustfile.py --host http://127.0.0.1:8888
                # Then open http://localhost:8089
                ```
                """
            )

    # ================================================================
    # TAB 2: Packet Capture & Flow Extraction
    # ================================================================
    with tab_capture:
        st.subheader("PCAP to Flow Features")
        st.markdown(
            "Convert captured PCAP files into CIC-DDoS2019 compatible flow features (77 columns)."
        )

        col1, col2 = st.columns(2)
        with col1:
            pcap_path = st.text_input(
                "PCAP File Path",
                placeholder="C:\\captures\\traffic.pcap",
                help="Path to the PCAP file captured during simulation",
            )
        with col2:
            output_csv = st.text_input(
                "Output CSV Path",
                value="flows/generated_flows.csv",
                help="Where to save the extracted flow CSV",
            )

        use_cic = st.checkbox("Try CICFlowMeter first", value=True,
                              help="Falls back to scapy if CICFlowMeter is not installed")
        flow_timeout = st.number_input("Flow Timeout (seconds)", value=120.0, min_value=1.0)

        if st.button("🔄 Extract Flow Features", type="primary", use_container_width=True):
            if not pcap_path:
                st.error("Please specify a PCAP file path.")
            else:
                with st.spinner("Extracting flow features..."):
                    result = api_post_json("/extract_flows", {
                        "pcap_path": pcap_path,
                        "output_csv": output_csv,
                        "use_cicflowmeter": use_cic,
                        "flow_timeout": flow_timeout,
                    })
                if result and result.get("status") == "success":
                    st.success(
                        f"✅ Extracted **{result['num_flows']}** flows with "
                        f"**{result['num_features']}** features → `{result['output_csv']}`"
                    )
                elif result:
                    st.error(f"Extraction failed: {result}")

        st.divider()

        # Upload & preview existing flow CSV
        st.subheader("Preview Flow CSV")
        flow_upload = st.file_uploader("Upload flow CSV for preview", type=["csv"], key="flow_preview")
        if flow_upload:
            df = pd.read_csv(flow_upload, nrows=20)
            st.dataframe(df, use_container_width=True)
            st.caption(f"{df.shape[1]} columns, showing first 20 rows")

        with st.expander("📋 CICFlowMeter Installation"):
            st.markdown(
                """
                **CICFlowMeter** is the standard tool for converting PCAP files to
                CIC-DDoS2019 compatible flow features.

                1. Download from [GitHub](https://github.com/ahlashkari/CICFlowMeter)
                2. Install Java 8+ (required dependency)
                3. Set `CICFLOWMETER_PATH` environment variable, or place in PATH
                4. If CICFlowMeter is unavailable, the system uses a scapy-based
                   fallback extractor that produces compatible features

                **Fallback (scapy):**
                ```bash
                pip install scapy
                python -m flows.extract --pcap traffic.pcap --output flows/output.csv
                ```
                """
            )

    # ================================================================
    # TAB 3: End-to-End Pipeline
    # ================================================================
    with tab_pipeline:
        st.subheader("End-to-End Detection Pipeline")
        st.markdown(
            """
            The complete pipeline runs these steps in sequence:

            ```
            1. Start Victim Server        →  python -m simulation.victim_server
            2. Start Packet Capture        →  Wireshark on loopback interface
            3. Run Attack Simulation       →  python -m simulation.http_flood
            4. Stop Capture → Save PCAP    →  File → Save As → traffic.pcap
            5. Extract Flow Features       →  python -m flows.extract --pcap traffic.pcap
            6. Run ML Detection            →  POST /predict_batch with flow CSV
            7. View Results                →  This dashboard (Batch Prediction page)
            ```
            """
        )

        st.divider()

        # Architecture diagram
        st.subheader("System Architecture")
        st.markdown(
            """
            ```
            Attacker Script (Python / Locust)
                    ↓
            Victim Server (FastAPI :8888)
                    ↓
            Packet Capture (Wireshark)
                    ↓
            PCAP File
                    ↓
            Flow Feature Extraction (CICFlowMeter / scapy)
                    ↓
            CSV Flow Data (77 Features)
                    ↓
            FastAPI Backend (ML Inference :8000)
                    ↓
            Ensemble Prediction + Severity Analysis
                    ↓
            Streamlit Dashboard (:8501)
            ```
            """
        )

        st.divider()

        # Quick-start pipeline
        st.subheader("Quick Start Commands")
        st.code(
            """# Terminal 1: Start the victim server
python -m simulation.victim_server --port 8888

# Terminal 2: Start the detection backend
uvicorn backend.main:app --host 0.0.0.0 --port 8000

# Terminal 3: Start the dashboard
streamlit run frontend/app.py

# Terminal 4: Run attack simulation
python -m simulation.http_flood --target http://127.0.0.1:8888 \\
       --profile mixed --threads 50 --duration 60 --rate 100

# After capturing traffic with Wireshark:
python -m flows.extract --pcap traffic.pcap --output flows/flows.csv
""",
            language="bash",
        )


# ---------------------------------------------------------------------------
# Main navigation
# ---------------------------------------------------------------------------

def main():
    st.set_page_config(
        page_title="DDoS Detection System",
        page_icon="🛡️",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    st.sidebar.title("Navigation")
    page = st.sidebar.radio(
        "Go to",
        ["Dashboard", "Single Prediction", "Batch Prediction", "Simulation & Capture", "Analytics"],
    )

    st.sidebar.divider()
    st.sidebar.caption(
        "DDoS Detection & Severity Prediction System  \n"
        "CIC-DDoS2019 Dataset  \n"
        "RF · XGBoost · LSTM · TFT + GenAI"
    )

    if page == "Dashboard":
        page_dashboard()
    elif page == "Single Prediction":
        page_single_prediction()
    elif page == "Batch Prediction":
        page_batch_prediction()
    elif page == "Simulation & Capture":
        page_simulation()
    elif page == "Analytics":
        page_analytics()


if __name__ == "__main__":
    main()
