"""Home page.  Run from the project folder:  streamlit run frontend/app.py"""
import streamlit as st

from api_client import DISCLAIMER, call_or_stop

st.set_page_config(page_title="Student Performance Prediction", layout="wide")
st.title("Student Performance Prediction System")
st.warning(DISCLAIMER)

health = call_or_stop("GET", "/health")
if health["model_loaded"]:
    st.success("Backend is running and the model is loaded.")
else:
    st.error("Backend is running, but the model could not be loaded.")
st.write("Use the sidebar to open a page.")
