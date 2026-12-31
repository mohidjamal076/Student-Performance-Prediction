import streamlit as st

from api_client import DISCLAIMER, ApiError, call
from batch_utils import COLUMNS, read_csv, results_table, validate

st.title("Batch Prediction")
st.caption(f"Required columns: {', '.join(COLUMNS)}. Extra columns are ignored.")
uploaded = st.file_uploader("Upload a CSV file", type="csv")
default = st.selectbox("Subject to use if the file has no subject column",
                       ["(none)", "Math", "Portuguese"])

if uploaded is None:
    st.session_state.pop("batch", None)
    st.stop()

try:
    uploaded.seek(0)
    frame = read_csv(uploaded)
except Exception as error:
    st.error(f"Could not read the CSV file: {error}")
    st.stop()

records, errors = validate(frame, None if default == "(none)" else default)
for message in errors:
    st.error(message)
if errors:
    st.stop()

st.success(f"{len(records)} rows are ready.")
if st.button("Predict all"):
    try:
        response = call("POST", "/predict/batch", json={"records": records})
    except ApiError as error:
        st.session_state.pop("batch", None)
        st.error(str(error))
    else:
        st.session_state["batch"] = (records,
                                     results_table(records,
                                                   response["predictions"]))

# Show results only if they belong to the file currently uploaded.
if "batch" in st.session_state and st.session_state["batch"][0] == records:
    table = st.session_state["batch"][1]
    st.dataframe(table, hide_index=True)
    st.download_button("Download results (CSV)", table.to_csv(index=False),
                       "predictions.csv", "text/csv")
    st.caption(DISCLAIMER)
