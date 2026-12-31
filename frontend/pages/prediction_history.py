import pandas as pd
import streamlit as st

from api_client import call_or_stop

st.title("Prediction History")
limit = st.slider("Records to show", 10, 1000, 100, step=10)
history = call_or_stop("GET", "/predictions/history", params={"limit": limit})

if not history:
    st.info("No predictions yet.")
    st.stop()

table = pd.DataFrame([{
    "prediction_id": h["prediction_id"],
    "date_time_utc": h["created_at"],
    "predicted_category": h["predicted_category"],
    **{f"prob_{k}": round(v, 4) for k, v in h["probabilities"].items()},
    **h["input"],
    "model": f"{h['model_name']} v{h['model_version']}",
} for h in history])
st.dataframe(table, hide_index=True)
st.download_button("Download history (CSV)", table.to_csv(index=False),
                   "history.csv", "text/csv")
