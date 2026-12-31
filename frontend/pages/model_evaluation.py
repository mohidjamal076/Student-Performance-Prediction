import pandas as pd
import streamlit as st

from api_client import call_or_stop

st.title("Model Evaluation")
data = call_or_stop("GET", "/model/metrics")
m = data["test_metrics"]
st.caption(f"{data['model_name']} ({data['variant']}), "
           f"version {data['model_version']}. Test-set results.")

a, b, c, d = st.columns(4)
a.metric("Accuracy", f"{m['accuracy']:.3f}")
b.metric("Macro precision", f"{m['macro_precision']:.3f}")
c.metric("Macro recall", f"{m['macro_recall']:.3f}")
d.metric("Macro F1", f"{m['macro_f1']:.3f}")
st.write(f"Weighted F1: {m['weighted_f1']:.3f} | "
         f"Recall for Poor: {m['poor_recall']:.3f}")

st.subheader("Confusion matrix (rows: actual, columns: predicted)")
labels = data["labels"]
st.table(pd.DataFrame(data["confusion_matrix"], index=labels, columns=labels))

st.subheader("Model comparison")
if data["model_comparison"]:
    table = pd.DataFrame(data["model_comparison"])
    table["model"] = table["model"] + " (" + table["variant"] + ")"
    scores = [c for c in ("cv_macro_f1", "test_macro_f1", "test_accuracy")
              if c in table]
    table[scores] = table[scores].astype(float)
    st.bar_chart(table.set_index("model")[scores], stack=False, horizontal=True)
    st.dataframe(table[["model"] + scores], hide_index=True)
    st.caption("Models are chosen on cross-validation (cv) scores, "
               "not on test scores.")
else:
    st.info("reports/model_comparison.csv was not found.")
