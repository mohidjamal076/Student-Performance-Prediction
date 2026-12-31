import pandas as pd
import streamlit as st

from api_client import DISCLAIMER, LABELS, ApiError, call

STUDY = {1: "Under 2 hours", 2: "2 to 5 hours", 3: "5 to 10 hours",
         4: "Over 10 hours"}
EDU = {0: "None", 1: "Primary (to 4th grade)", 2: "5th to 9th grade",
       3: "Secondary", 4: "Higher"}


def number(column, label, key, low, high, value):
    return column.number_input(label, low, high, value, step=1, key=key)


st.title("Single Student Prediction")
with st.form("student"):
    left, right = st.columns(2)
    left.subheader("Grades and attendance")
    g1 = number(left, "First period grade (G1)", "G1", 0, 20, 11)
    g2 = number(left, "Second period grade (G2)", "G2", 0, 20, 11)
    failures = number(left, "Past class failures", "failures", 0, 4, 0)
    absences = number(left, "Absences", "absences", 0, 93, 4)
    subject = left.selectbox("Subject", ["Math", "Portuguese"], key="subject")

    right.subheader("Student and family")
    age = number(right, "Age", "age", 15, 22, 17)
    studytime = right.selectbox("Weekly study time", list(STUDY), index=1,
                                format_func=STUDY.get, key="studytime")
    medu = right.selectbox("Mother's education", list(EDU), index=3,
                           format_func=EDU.get, key="Medu")
    fedu = right.selectbox("Father's education", list(EDU), index=3,
                           format_func=EDU.get, key="Fedu")
    internet = right.selectbox("Internet access at home", ["yes", "no"],
                               key="internet")
    submitted = st.form_submit_button("Predict")

if submitted:
    record = {"G1": int(g1), "G2": int(g2), "failures": int(failures),
              "absences": int(absences), "studytime": studytime,
              "Medu": medu, "Fedu": fedu, "internet": internet,
              "age": int(age), "subject": subject}
    try:
        result = call("POST", "/predict", json=record)
    except ApiError as error:
        st.error(str(error))
    else:
        category = result["predicted_category"]
        confidence = result["probabilities"][category]
        st.subheader(LABELS[category])
        st.metric("Predicted category", category)
        st.write(f"Model probability for this category: {confidence:.1%}")
        for name in ("Poor", "Average", "Good"):
            p = result["probabilities"][name]
            st.progress(min(max(p, 0.0), 1.0), text=f"{name}: {p:.1%}")
        st.bar_chart(pd.Series(result["probabilities"], name="probability"))
        st.caption(f"{result['model_name']} v{result['model_version']}, "
                   f"prediction ID {result['prediction_id']}. {DISCLAIMER}")
        st.subheader("Information entered")
        st.dataframe(pd.DataFrame([record]), hide_index=True)
