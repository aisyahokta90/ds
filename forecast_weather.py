import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor


def render():
    st.title("Perkiraan Kualitas Udara Per Jam (Gaya Weather App)")

    targets = ["PM2.5", "PM10", "SO2", "CO", "O3", "NO2"]

    # ---------- Styling ----------
    st.markdown("""
    <style>
    .block-container {padding-top: 1.2rem; padding-bottom: 2rem;}

    .card {
      background: white;
      border: 1px solid rgba(49, 51, 63, 0.10);
      border-radius: 14px;
      padding: 14px 16px;
      box-shadow: 0 2px 10px rgba(0,0,0,0.04);
    }

    .label {
      font-size: 12px;
      color: rgba(49, 51, 63, 0.65);
      margin-bottom: 6px;
    }

    .value {
      font-size: 22px;
      font-weight: 700;
      color: rgba(49, 51, 63, 0.95);
      line-height: 1.2;
    }

    .badge {
      display: inline-block;
      padding: 6px 10px;
      border-radius: 999px;
      font-size: 12px;
      font-weight: 700;
      border: 1px solid rgba(49, 51, 63, 0.10);
    }

    .badge-good {background: rgba(34,197,94,0.15); color: rgb(21,128,61);}
    .badge-moderate {background: rgba(234,179,8,0.18); color: rgb(161,98,7);}
    .badge-usg {background: rgba(249,115,22,0.16); color: rgb(154,52,18);}
    .badge-unhealthy {background: rgba(239,68,68,0.16); color: rgb(153,27,27);}
    .badge-very {background: rgba(168,85,247,0.16); color: rgb(107,33,168);}
    .badge-hazard {background: rgba(17,24,39,0.12); color: rgb(17,24,39);}

    .chart-card {
      background: white;
      border: 1px solid rgba(49, 51, 63, 0.10);
      border-radius: 14px;
      padding: 10px 10px 6px 10px;
    }
    </style>
    """, unsafe_allow_html=True)

    # ---------- Helpers ----------
    def category_badge(cat: str) -> str:
        c = (cat or "").lower()
        if c == "good":
            cls = "badge-good"
        elif c == "moderate":
            cls = "badge-moderate"
        elif "sensitive" in c:
            cls = "badge-usg"
        elif c == "unhealthy":
            cls = "badge-unhealthy"
        elif "very" in c:
            cls = "badge-very"
        elif "hazard" in c:
            cls = "badge-hazard"
        else:
            cls = "badge-hazard"
        return f'<span class="badge {cls}">{cat}</span>'

    def compute_max_critical_and_category(row_dict):
        values = {k: row_dict.get(k) for k in targets}
        values_num = {
            k: (float(v) if v is not None and pd.notna(v) else np.nan)
            for k, v in values.items()
        }

        max_val = np.nanmax(list(values_num.values()))
        if np.isnan(max_val):
            return np.nan, None, "Unknown"

        critical = max(
            values_num,
            key=lambda k: (-np.inf if np.isnan(values_num[k]) else values_num[k])
        )

        if max_val <= 50:
            cat = "Good"
        elif max_val <= 100:
            cat = "Moderate"
        elif max_val <= 150:
            cat = "Unhealthy for Sensitive Groups"
        elif max_val <= 200:
            cat = "Unhealthy"
        elif max_val <= 300:
            cat = "Very Unhealthy"
        else:
            cat = "Hazardous"

        return float(max_val), critical, cat

    def robust_read_csv(file_obj_or_path):
        df_try = pd.read_csv(file_obj_or_path)
        if df_try.shape[1] <= 1:
            df_try = pd.read_csv(file_obj_or_path, sep=";")
        return df_try

    # ---------- Load data ----------
    df = robust_read_csv("air_quality_yogja_apr_2021_cleaned.csv")

    # ---------- Datetime parsing ----------
    if "Datetime" in df.columns:
        df["Datetime"] = pd.to_datetime(df["Datetime"], errors="coerce")
    elif ("Date" in df.columns) and ("Time" in df.columns):
        df["Datetime"] = pd.to_datetime(
            df["Date"].astype(str).str.strip() + " " + df["Time"].astype(str).str.strip(),
            errors="coerce",
            dayfirst=True
        )
    else:
        st.error("Kolom waktu tidak ditemukan. Pastikan ada Date+Time atau Datetime.")
        st.stop()

    df = df.dropna(subset=["Datetime"]).sort_values("Datetime").reset_index(drop=True)

    # ---------- Validate pollutants ----------
    missing_targets = [c for c in targets if c not in df.columns]
    if missing_targets:
        st.error(f"Kolom polutan tidak lengkap: {missing_targets}")
        st.stop()

    for c in targets:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    # ---------- Feature engineering lag 1 jam ----------
    for col in targets:
        df[f"{col}_lag1"] = df[col].shift(1)

    df_model = df.dropna(subset=[f"{c}_lag1" for c in targets]).reset_index(drop=True)

    X = df_model[[f"{c}_lag1" for c in targets]]
    y = df_model[targets]

    if X.empty or y.empty:
        st.error("Data training kosong setelah membuat fitur lag. Cek apakah data polutan banyak NaN.")
        st.stop()

    st.subheader("Konfigurasi Model & Forecast")
    left_cfg, right_cfg = st.columns([1.2, 1.8], gap="large")

    with left_cfg:
        model_choice = st.selectbox("Pilih model", ["Linear Regression", "Random Forest"], index=0)
        n_steps = st.number_input("Jumlah jam forecast", 1, 240, 72)
        hours_show = st.number_input(
            "Tampilkan (jam pertama)",
            min_value=1,
            max_value=int(n_steps),
            value=min(24, int(n_steps))
        )

    with right_cfg:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown('<div class="label">Dataset Model</div>', unsafe_allow_html=True)
        st.markdown(
            f'<div class="value" style="font-size:18px;">X: {X.shape} | y: {y.shape}</div>',
            unsafe_allow_html=True
        )
        st.markdown('<div style="height:6px;"></div>', unsafe_allow_html=True)
        st.markdown(
            '<div style="font-size:12px; color: rgba(49,51,63,0.75);">'
            'Fitur: lag 1 jam untuk masing masing polutan. Target: nilai polutan pada jam berikutnya.'
            '</div>',
            unsafe_allow_html=True
        )
        st.markdown('</div>', unsafe_allow_html=True)

    # ---------- Train model ----------
    lr = LinearRegression()
    lr.fit(X, y)

    rf = RandomForestRegressor(n_estimators=300, random_state=42, n_jobs=-1)
    rf.fit(X, y)

    # ---------- Forecast ----------
    last_time = df["Datetime"].iloc[-1]
    current_state = df[targets].iloc[-1].astype(float).values

    if np.any(pd.isna(current_state)):
        st.error("Nilai polutan terakhir masih ada NaN, tidak bisa dipakai sebagai initial state.")
        st.stop()

    future_rows = []
    for step in range(1, int(n_steps) + 1):
        next_time = last_time + pd.Timedelta(hours=step)
        x_input = current_state.reshape(1, -1)

        if model_choice == "Linear Regression":
            next_pred = lr.predict(x_input).flatten()
        else:
            next_pred = rf.predict(x_input).flatten()

        row = {"Datetime": next_time}
        for i, col in enumerate(targets):
            row[col] = float(next_pred[i])

        max_val, critical, cat = compute_max_critical_and_category(row)
        row["Max"] = max_val
        row["Critical Component"] = critical
        row["Category"] = cat

        future_rows.append(row)
        current_state = next_pred

    forecast_df = pd.DataFrame(future_rows)

    # ---------- Weather-like cards ----------
    st.subheader("Ringkasan Prediksi (Jam Terdekat)")

    nearest = forecast_df.iloc[0].to_dict()
    max_val = nearest.get("Max")
    critical = nearest.get("Critical Component")
    cat = nearest.get("Category")
    dt_show = nearest.get("Datetime")

    top1, top2 = st.columns([1.2, 2.8], gap="large")

    with top1:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown('<div class="label">Kategori</div>', unsafe_allow_html=True)
        st.markdown(category_badge(cat), unsafe_allow_html=True)

        st.markdown('<div style="height:10px;"></div>', unsafe_allow_html=True)
        st.markdown('<div class="label">Max Index</div>', unsafe_allow_html=True)
        st.markdown(f'<div class="value">{int(max_val) if pd.notna(max_val) else "-"}</div>', unsafe_allow_html=True)

        st.markdown('<div style="height:10px;"></div>', unsafe_allow_html=True)
        st.markdown('<div class="label">Critical Component</div>', unsafe_allow_html=True)
        st.markdown(
            f'<div class="value" style="font-size:18px;">{critical if critical else "-"}</div>',
            unsafe_allow_html=True
        )

        st.markdown('<div style="height:10px;"></div>', unsafe_allow_html=True)
        st.markdown('<div class="label">Waktu Prediksi</div>', unsafe_allow_html=True)
        st.markdown(f'<div style="font-size:12px; color: rgba(49,51,63,0.75);">{dt_show}</div>', unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

    with top2:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown('<div class="label">Indikator Polusi (Prediksi Jam Terdekat)</div>', unsafe_allow_html=True)

        mcols = st.columns(3, gap="medium")
        metrics_list = [(targets[0], nearest.get(targets[0])),
                        (targets[1], nearest.get(targets[1])),
                        (targets[2], nearest.get(targets[2])),
                        (targets[3], nearest.get(targets[3])),
                        (targets[4], nearest.get(targets[4])),
                        (targets[5], nearest.get(targets[5]))]

        for i, (pol, val) in enumerate(metrics_list):
            with mcols[i % 3]:
                v = f"{val:.1f}" if val is not None and pd.notna(val) else "-"
                st.markdown(f"""
                <div style="margin-top:10px;">
                  <div class="label">{pol}</div>
                  <div class="value">{v}</div>
                </div>
                """, unsafe_allow_html=True)

        st.markdown('</div>', unsafe_allow_html=True)

    # ---------- Table ----------
    st.subheader("Tabel Perkiraan Per Jam")
    st.caption("Tabel menampilkan kategori, max index, komponen kritis, dan nilai prediksi tiap polutan per jam.")
    view_cols = ["Datetime", "Category", "Max", "Critical Component"] + targets
    st.dataframe(forecast_df[view_cols].head(int(hours_show)), use_container_width=True)

    # ---------- Charts ----------
    st.subheader("Grafik Per Jam (Ringkas per Indikator)")
    st.caption("Tampilan grafik ringkas agar tidak memakan tinggi halaman.")

    plot_df = forecast_df.head(int(hours_show))
    grid_cols = st.columns(3, gap="medium")

    for i, pol in enumerate(targets):
        with grid_cols[i % 3]:
            st.markdown('<div class="chart-card">', unsafe_allow_html=True)

            fig, ax = plt.subplots(figsize=(2.4, 1.1))
            ax.plot(plot_df["Datetime"], plot_df[pol], linewidth=0.9)

            ax.set_title(pol, fontsize=7, pad=1)
            ax.tick_params(axis="x", labelsize=5, rotation=25, pad=1)
            ax.tick_params(axis="y", labelsize=5, pad=1)

            ax.set_xlabel("")
            ax.set_ylabel("")

            ax.spines["top"].set_alpha(0.2)
            ax.spines["right"].set_alpha(0.2)
            ax.spines["left"].set_alpha(0.2)
            ax.spines["bottom"].set_alpha(0.2)

            st.pyplot(fig, use_container_width=True)
            st.markdown('</div>', unsafe_allow_html=True)

    # ---------- Download ----------
    csv_bytes = forecast_df[view_cols].to_csv(index=False).encode("utf-8")
    st.download_button(
        "Download hasil forecast (CSV)",
        data=csv_bytes,
        file_name=f"forecast_{int(n_steps)}jam_{model_choice.replace(' ', '_').lower()}.csv",
        mime="text/csv"
    )
