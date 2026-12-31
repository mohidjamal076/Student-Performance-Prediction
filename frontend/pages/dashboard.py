import pandas as pd
import streamlit as st

from api_client import call_or_stop

st.title("Dashboard")
info = call_or_stop("GET", "/model/info")
metrics = call_or_stop("GET", "/model/metrics")["test_metrics"]
stats = call_or_stop("GET", "/predictions/stats")

a, b, c = st.columns(3)
a.metric("Selected model", info["model_name"])
b.metric("Model version", info["model_version"])
c.metric("Categories", len(info["categories"]))
d, e, f = st.columns(3)
d.metric("Test accuracy", f"{metrics['accuracy']:.3f}")
e.metric("Test macro F1", f"{metrics['macro_f1']:.3f}")
f.metric("Predictions made", stats["total"])

st.subheader("Predictions by category")
if stats["total"]:
    st.bar_chart(pd.Series(stats["by_category"], name="count"))
else:
    st.info("No predictions yet.")
