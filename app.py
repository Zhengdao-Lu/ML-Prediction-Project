import pandas as pd
import streamlit as st

st.title("Boston Logan flight disruptions")
st.write("Model performance on the 2025 test flights. Lower Brier scores are better.")

scores = pd.DataFrame({
    "Model": ["Logistic regression", "Boosted trees"],
    "Brier score": [0.1381, 0.1369]
})

st.bar_chart(scores, x="Model", y="Brier score")
