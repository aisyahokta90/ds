import streamlit as st
import forecast_basic
import forecast_weather

st.set_page_config(page_title="Air Quality Forecast", layout="wide")

if "view" not in st.session_state:
    st.session_state.view = "home"

c1, c2 = st.columns(2)
with c1:
    if st.button("Tampilan 1  LR vs Random Forest", use_container_width=True):
        st.session_state.view = "basic"
with c2:
    if st.button("Tampilan 2  Weather Style", use_container_width=True):
        st.session_state.view = "weather"

st.divider()

if st.session_state.view == "home":
    st.title("Pilih Tampilan")
    st.write("Klik salah satu tombol di atas.")
elif st.session_state.view == "basic":
    forecast_basic.render()
elif st.session_state.view == "weather":
    forecast_weather.render()
