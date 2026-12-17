from datetime import date, timedelta
from pathlib import Path

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st

from labels import AIRLINES, AIRPORTS

st.set_page_config(page_title="Boston Logan | Compare flights", layout="wide")
st.html("""<style>
.block-container {max-width: 980px; padding-top: 3.3rem; padding-bottom: 1.5rem}
h1 {letter-spacing: -.03em; font-size: clamp(1.6rem, 4vw, 2.2rem) !important}
[data-testid="stVerticalBlock"] {gap: .65rem}
[data-testid="stColumn"] [data-testid="stVerticalBlock"] {gap: .42rem}
[data-testid="stColumn"]:has(.st-key-risk_A) {border-top: 3px solid #138A7C}
[data-testid="stColumn"]:has(.st-key-risk_B) {border-top: 3px solid #527FC6}
.risk {display:flex; align-items:baseline; flex-wrap:wrap; gap:0 1rem; margin-top:.25rem}
.risk strong {font-size:1.95rem; letter-spacing:-.03em}
.risk span {font-size:.95rem}
</style>""")


@st.cache_resource
def load_model_and_interval():
    return joblib.load(Path(__file__).with_name("model.pkl"))


def hour_label(hour):
    clock = hour % 12 or 12
    return f"{clock}:00–{clock}:59 {'AM' if hour < 12 else 'PM'}"


def predict(rows):
    model = saved["model"]
    x = pd.DataFrame(rows, columns=model.feature_names_in_)
    risk = model.predict_proba(x)[:, 1]
    design = np.column_stack([np.ones(len(x)), model[0].transform(x).toarray()])
    variance = ((design @ saved["covariance"]) * design).sum(axis=1)
    margin = 1.96 * np.sqrt(np.maximum(variance, 0))
    log_odds = model.decision_function(x)
    low = 1 / (1 + np.exp(-(log_odds - margin)))
    high = 1 / (1 + np.exp(-(log_odds + margin)))
    return risk, low, high, design


saved = load_model_and_interval()
options = saved["flight_options"]
st.title("Compare flights from Boston Logan")
st.write("Choose two flights to compare the risk of cancellation or a departure delay of 30+ minutes.")

destinations = sorted(options.Destination.unique(), key=AIRPORTS.get)
left, right = st.columns(2)
dest = left.selectbox("Destination", destinations, index=destinations.index("DCA"),
                      format_func=lambda d: f"{AIRPORTS[d]} ({d})")
today = date.today()
friday = today + timedelta(days=(4 - today.weekday()) % 7)
day = right.date_input("Travel date", value=friday, format="MM/DD/YYYY")

route = options[options.Destination == dest]
carriers = route.groupby("Airline", observed=True).Flights.sum().sort_values(ascending=False).index.tolist()
letters = "AB" if len(route) > 1 else "A"
cards = st.columns(len(letters), border=True)
rows, counts = [], []
for letter, card in zip(letters, cards):
    another = letter == "B" and (route.Airline == carriers[0]).sum() == 1
    airline = card.selectbox(
        f"Flight {letter} · Airline", carriers, index=int(another),
        format_func=lambda a: f"{AIRLINES[a]} ({a})", key=f"{dest}_{letter}_air",
    )
    service = route[route.Airline == airline].set_index("Scheduled hour").Flights
    hours = sorted(service.index)
    popular = sorted(service.nlargest(2).index)
    default = popular[0] if letter == "A" else popular[-1]
    hour = card.selectbox(
        "Departure time in Boston", hours, index=hours.index(default),
        format_func=hour_label, key=f"{dest}_{letter}_{airline}_hour",
    )
    rows.append([airline, dest, hour, day.month, day.weekday()])
    counts.append(int(service.loc[hour]))

risk, low, high, design = predict(rows)
for i, card in enumerate(cards):
    with card.container(key=f"risk_{letters[i]}"):
        st.html(f'<div class="risk"><strong>{risk[i]:.1%}</strong>'
                f'<span>Approx. 95% CI &nbsp;{low[i]:.1%} – {high[i]:.1%}</span></div>')
        if counts[i] < 30:
            st.caption("Limited data · Fewer than 30 matching flights.")

data = pd.DataFrame({"Flight": [f"Flight {k}" for k in letters], "Risk": risk, "Low": low, "High": high})
base = alt.Chart(data).encode(
    y=alt.Y("Flight:N", title=None, axis=alt.Axis(labelFontSize=14, labelPadding=10)),
    color=alt.Color("Flight:N", legend=None, scale=alt.Scale(range=["#138A7C", "#527FC6"])),
    tooltip=["Flight", alt.Tooltip("Risk:Q", format=".1%"),
             alt.Tooltip("Low:Q", format=".1%"), alt.Tooltip("High:Q", format=".1%")],
)
scale = alt.Scale(domain=[0, min(1.0, max(0.5, np.ceil(high.max() * 10) / 10))])
axis = alt.Axis(format=".0%", tickCount=5, title=None)
interval = base.mark_rule(strokeWidth=6, strokeCap="round").encode(
    x=alt.X("Low:Q", scale=scale, axis=axis), x2="High:Q")
dot = base.mark_circle(size=200, opacity=1, stroke="white", strokeWidth=2).encode(
    x=alt.X("Risk:Q", scale=scale, axis=axis))
chart = (interval + dot).properties(height=52 * len(rows) + 25).configure_view(stroke=None)
st.altair_chart(chart, width="stretch")
st.caption("Dots show estimated risk. Lines show approximate 95% confidence intervals based on past flights. No live data.")

st.subheader("Recommendation")
if len(rows) == 1:
    st.write("Only one option here. Choose another destination to compare flights.")
elif rows[0] == rows[1]:
    st.write("Same flight details. Change one airline or departure time.")
elif min(counts) < 30:
    st.write("Too few similar flights to recommend one option. Choose by fare and schedule.")
else:
    a, b = np.argsort(risk)
    gap = 100 * (risk[b] - risk[a])
    slopes = (risk * (1 - risk))[:, None] * design
    difference = slopes[b] - slopes[a]
    margin = 1.96 * 100 * np.sqrt(max(0, difference @ saved["covariance"] @ difference))

    if round(gap - margin, 1) > 0:
        st.write(
            f"If both flights work for you and fares are similar, choose **Flight {letters[a]}**. "
            f"Its estimated disruption risk is **{gap:.1f} percentage points lower** "
            f"(approx. 95% CI: {gap - margin:.1f} to {gap + margin:.1f} points)."
        )
    else:
        st.write("There’s no clear difference in disruption risk. Choose by fare and schedule.")
