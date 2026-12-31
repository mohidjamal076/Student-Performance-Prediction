"""CSV checks and result formatting for batch prediction."""
import pandas as pd

COLUMNS = ["G1", "G2", "failures", "absences", "studytime", "Medu", "Fedu",
           "internet", "age", "subject"]
TEXT = ["internet", "subject"]


def read_csv(file):
    # sep=None detects commas or the semicolons used by the UCI files.
    return pd.read_csv(file, sep=None, engine="python")


def validate(frame, default_subject=None):
    """Return (records, errors). Ranges are checked by the API."""
    frame = frame.rename(columns=str.strip)
    if "subject" not in frame.columns and default_subject:
        frame = frame.assign(subject=default_subject)
    missing = [c for c in COLUMNS if c not in frame.columns]
    if missing:
        return [], [f"Missing columns: {', '.join(missing)}"]
    if frame.empty:
        return [], ["The file has no rows."]
    if len(frame) > 1000:
        return [], ["At most 1000 rows are allowed per upload."]
    frame = frame[COLUMNS].copy()
    errors = []
    for column in COLUMNS:
        if frame[column].isna().any():
            errors.append(f"Column {column} has empty values.")
        elif column in TEXT:
            frame[column] = frame[column].astype(str).str.strip()
        else:
            numbers = pd.to_numeric(frame[column], errors="coerce")
            if numbers.isna().any() or (numbers % 1 != 0).any():
                errors.append(f"Column {column} must contain whole numbers.")
            else:
                frame[column] = numbers.astype(int)
    return ([], errors) if errors else (frame.to_dict("records"), [])


def results_table(records, predictions):
    rows = []
    for record, p in zip(records, predictions):
        rows.append({**record,
                     "prediction_id": p["prediction_id"],
                     "predicted_category": p["predicted_category"],
                     **{f"prob_{k}": round(v, 4)
                        for k, v in p["probabilities"].items()}})
    return pd.DataFrame(rows)
