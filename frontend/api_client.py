"""All communication with the backend. The frontend never loads the model."""
import os

import requests
import streamlit as st

DISCLAIMER = ("This is an educational estimate from past data. It is not a "
              "definitive judgment about a student's ability or future.")
LABELS = {"Good": "Likely to perform well",
          "Average": "Likely to perform at an average level",
          "Poor": "May experience academic difficulties"}


class ApiError(Exception):
    pass


def describe(detail):
    """Turn FastAPI's validation errors into readable lines."""
    if not isinstance(detail, list):
        return str(detail)
    lines = []
    for error in detail[:10]:
        loc = [x for x in error.get("loc", []) if x != "body"]
        if len(loc) >= 2 and loc[0] == "records":
            where = f"Row {loc[1] + 1}, {'.'.join(map(str, loc[2:]))}"
        else:
            where = ".".join(map(str, loc))
        lines.append(f"{where}: {error.get('msg')}")
    if len(detail) > 10:
        lines.append(f"... and {len(detail) - 10} more")
    return "\n\n".join(lines)


def call(method, path, **kwargs):
    base = os.getenv("API_URL", "http://127.0.0.1:8000")
    try:
        response = requests.request(method, base + path, timeout=30, **kwargs)
    except requests.RequestException:
        raise ApiError(f"Cannot reach the API at {base}. Is the backend running?")
    if response.ok:
        return response.json()
    try:
        detail = response.json().get("detail")
    except ValueError:
        detail = response.text
    raise ApiError(f"Error {response.status_code}\n\n{describe(detail)}")


def call_or_stop(method, path, **kwargs):
    """For pages: show the error and stop instead of crashing."""
    try:
        return call(method, path, **kwargs)
    except ApiError as error:
        st.error(str(error))
        st.stop()
