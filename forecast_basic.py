import pandas as pd
import numpy as np
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def render():
    st.title("Forecast Kualitas Udara Yogyakarta (LR vs Random Forest)")

    targets = ["PM2.5", "PM10", "SO2", "CO", "O3", "NO2"]

    uploaded = st.file_uploader("Upload psi-jogja-apr-2021.csv (separator ;)", type=["csv"])
    if uploaded is not None:
        df = pd.read_csv(uploaded, sep=";")
    else:
        df = pd.read_csv("psi-jogja-apr-2021.csv", sep=";")

    st.subheader("Preview Data Mentah")
    st.dataframe(df.head(10), use_container_width=True)

    # --- Data Cleaning ---
    if ("Date" in df.columns) and ("Time" in df.columns):
        df["Datetime"] = pd.to_datetime(
            df["Date"].astype(str) + " " + df["Time"].astype(str),
            errors="coerce"
        )
    elif "Datetime" in df.columns:
        df["Datetime"] = pd.to_datetime(df["Datetime"], errors="coerce")
    else:
        st.error("Kolom waktu tidak ditemukan. Harus ada Datetime atau kombinasi Date dan Time.")
        st.stop()

    df = df.dropna(subset=["Datetime"]).sort_values("Datetime").reset_index(drop=True)

    missing_targets = [c for c in targets if c not in df.columns]
    if missing_targets:
        st.error(f"Kolom polutan tidak lengkap: {missing_targets}")
        st.stop()

    df["Hour"] = df["Datetime"].dt.hour

    # imputasi O3
    median_o3_per_hour = df.groupby("Hour")["O3"].median()
    df["O3"] = df["O3"].fillna(df["Hour"].map(median_o3_per_hour))

    st.subheader("Missing Value Setelah Cleaning")
    st.write(df.isna().sum())

    # --- Visualisasi (optional) ---
    with st.expander("Visualisasi (opsional)"):
        fig1, ax1 = plt.subplots(figsize=(10, 6))
        ax1.hist(df["PM2.5"].dropna(), bins=30)
        ax1.set_title("Distribusi PM2.5")
        ax1.set_xlabel("PM2.5 (µg/m³)")
        ax1.set_ylabel("Frekuensi")
        st.pyplot(fig1)

        fig2, ax2 = plt.subplots(figsize=(10, 6))
        df[targets].boxplot(ax=ax2)
        ax2.set_title("Boxplot Polutan untuk Deteksi Outlier")
        plt.xticks(rotation=45)
        st.pyplot(fig2)

        corr = df[targets].corr()
        fig3, ax3 = plt.subplots(figsize=(8, 6))
        sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1, ax=ax3)
        ax3.set_title("Heatmap Korelasi Antar Polutan")
        st.pyplot(fig3)

    # --- Feature engineering: lag 1 jam ---
    for col in targets:
        df[f"{col}_lag1"] = df[col].shift(1)

    df_model = df.dropna(subset=[f"{c}_lag1" for c in targets]).reset_index(drop=True)

    X = df_model[[f"{c}_lag1" for c in targets]]
    y = df_model[targets]

    st.subheader("Dataset Model")
    st.write("Shape X:", X.shape, "Shape y:", y.shape)
    st.dataframe(
        df_model[["Datetime"] + targets + [f"{c}_lag1" for c in targets]].head(10),
        use_container_width=True
    )

    # --- Training ---
    lr = LinearRegression()
    lr.fit(X, y)

    rf = RandomForestRegressor(n_estimators=300, random_state=42, n_jobs=-1)
    rf.fit(X, y)

    # --- Evaluasi in-sample ---
    y_pred_lr = lr.predict(X)
    y_pred_rf = rf.predict(X)

    def metrics(y_true, y_pred):
        return {
            "MAE": mean_absolute_error(y_true, y_pred),
            "MSE": mean_squared_error(y_true, y_pred),
            "RMSE": np.sqrt(mean_squared_error(y_true, y_pred)),
            "R2": r2_score(y_true, y_pred),
        }

    evaluation_df = pd.DataFrame([
        {"Model": "Linear Regression", **metrics(y, y_pred_lr)},
        {"Model": "Random Forest", **metrics(y, y_pred_rf)},
    ])

    st.subheader("Evaluasi (In-sample)")
    st.dataframe(evaluation_df, use_container_width=True)

    # --- Forecasting ---
    st.subheader("Rolling Forecast")
    model_choice = st.selectbox("Pilih model untuk forecast", ["Linear Regression", "Random Forest"])
    n_steps = st.number_input("Jumlah jam forecast", min_value=1, max_value=240, value=72, step=1)

    last_time = df["Datetime"].iloc[-1]
    current_state = df[targets].iloc[-1].astype(float).values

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
            row[f"{col}_pred"] = float(next_pred[i])
        future_rows.append(row)

        current_state = next_pred

    forecast_df = pd.DataFrame(future_rows)
    st.dataframe(forecast_df.head(24), use_container_width=True)

    csv_bytes = forecast_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        "Download Forecast CSV",
        data=csv_bytes,
        file_name=f"forecast_{int(n_steps)}jam_{model_choice.replace(' ', '_').lower()}.csv",
        mime="text/csv"
    )
