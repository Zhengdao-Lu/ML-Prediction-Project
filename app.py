"""Compare domestic departures from Boston using the saved logistic model."""
from datetime import date, timedelta
from pathlib import Path

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st

from labels import AIRLINES, AIRPORTS

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title="Boston Logan | Compare flights", layout="wide")
st.html("""<style>
.block-container {max-width: 1040px; padding-top: 3.3rem; padding-bottom: 2rem}
h1 {letter-spacing:-.035em; font-size:2.25rem!important}
h2,h3 {letter-spacing:-.02em}
[data-testid="stVerticalBlock"] {gap:0.6rem}
[data-testid="stColumn"] [data-testid="stVerticalBlock"] {gap:0.35rem}
[data-testid="stColumn"]:has(.st-key-flight_A) {border-top:3px solid #118778}
[data-testid="stColumn"]:has(.st-key-flight_B) {border-top:3px solid #4B75B3}
.st-key-flight_A [data-testid="stMetricValue"] {color:color-mix(in srgb, #118778 73%, var(--text-color))}
.st-key-flight_B [data-testid="stMetricValue"] {color:color-mix(in srgb, #4B75B3 73%, var(--text-color))}
[data-testid="stColumn"] [data-testid="stMetric"] {gap:.1rem}
[data-testid="stMarkdownContainer"] p {line-height:1.45}
@media(max-width:680px){h1{font-size:1.85rem!important}}
[data-testid="stMetricValue"] {font-size:1.85rem; font-weight:600}
[data-testid="stCaptionContainer"] {font-size:0.9rem}
</style>""")


@st.cache_resource
def load_model():
    return joblib.load(ROOT / "model.pkl")


@st.cache_data
def load_scores():
    return pd.read_csv(ROOT / "scores.csv")


def hour_label(h):
    clock = h % 12 or 12
    return f"{clock}:00–{clock}:59 {'AM' if h < 12 else 'PM'}"


def choose_flight(letter, route, day):
    carriers = route.groupby("Airline", observed=True)["Flights"].sum().sort_values(ascending=False)
    # If the first airline has only one time, start B on another airline when possible.
    second = letter == "B" and len(carriers) > 1 and sum(route.Airline == carriers.index[0]) == 1
    carrier = st.selectbox(
        "Operating airline", carriers.index.tolist(), key=f"{dest}_{letter}_air",
        index=int(second),
        format_func=lambda c: f"{AIRLINES.get(c, c)} ({c})",
    )
    service = route[route.Airline == carrier].set_index("Scheduled hour")["Flights"]
    hours = sorted(service.index)
    common = sorted(service.nlargest(2).index)
    default = common[0] if letter == "A" else common[-1]
    h = st.selectbox(
        "Departure hour in Boston", hours, index=hours.index(default),
        key=f"{dest}_{letter}_{carrier}_hour", format_func=hour_label,
    )
    return [carrier, dest, h, day.month, day.weekday()], int(service.loc[h])


def predict(rows):
    model = saved["model"]
    x = pd.DataFrame(rows, columns=model.feature_names_in_)
    risk = model.predict_proba(x)[:, 1]
    # Apply the same 200 weekly refits to both flights to preserve their shared uncertainty.
    encoded = model.named_steps["onehotencoder"].transform(x)
    log_odds = encoded @ saved["coefficients"].T + saved["intercepts"]
    draws = 1 / (1 + np.exp(-log_odds))
    return risk, draws


def money(value):
    return f"-${abs(value):,.2f}" if value < 0 else f"${value:,.2f}"


def dollars(text):
    # Streamlit treats pairs of dollar signs as math by default.
    st.markdown(text.replace("$", r"\$"))


saved = load_model()
options = saved["flight_options"]
scores = load_scores()
st.title("Compare flights from Boston Logan")
st.write("Compare the chance of a cancellation or a departure delay of 30 minutes or more.")
st.caption("Try the example or enter your trip. The choices come from past schedules. Check availability with the airline.")

destinations = sorted(options.Destination.unique(), key=lambda d: AIRPORTS.get(d, d))
left, right = st.columns([3, 2])
dest = left.selectbox("Flying to", destinations, index=destinations.index("DCA"),
                      format_func=lambda d: f"{AIRPORTS.get(d, d)} ({d})")
# Keep the Friday example from the report, even if the app is opened in a later year.
today = date.today()
example = date(today.year, 12, 18)
example += timedelta(days=(4 - example.weekday()) % 7)
if example < today:
    example = today + timedelta(days=(4 - today.weekday()) % 7)
day = right.date_input("Travel date", value=example, format="MM/DD/YYYY")
route = options[options.Destination == dest]
cards = st.columns(2, border=True)
cols = [card.container(key=f"flight_{letter}") for letter, card in zip("AB", cards)]
rows, sizes = [], []
for letter, col in zip("AB", cols):
    with col:
        st.markdown(f"**Flight {letter}**")
        row, count = choose_flight(letter, route, day)
        rows.append(row)
        sizes.append(count)

risk, draws = predict(rows)
lo, hi = np.quantile(draws, [0.025, 0.975], axis=1)
for i, col in enumerate(cols):
    col.metric("Estimated disruption risk", f"{risk[i]:.1%}")
    unit = "flight" if sizes[i] == 1 else "flights"
    col.caption(f"95% range **{lo[i]:.1%} to {hi[i]:.1%}** · {sizes[i]:,} past {unit} at this hour")

gap = 100 * (risk[1] - risk[0])
gap_draws = 100 * (draws[1] - draws[0])
glo, ghi = np.quantile(gap_draws, [0.025, 0.975])
sparse = min(sizes) < 30
if len(route) == 1:
    st.info("The training data have only one airline and hour for this route. Pick another destination to compare two options.")
elif rows[0] == rows[1]:
    st.info("These choices are identical. Change one airline or departure hour to compare flights.")
elif sparse:
    st.warning("At least one option has fewer than 30 past flights for this route, airline and hour. Treat the comparison with caution.")
elif glo <= 0 <= ghi:
    st.info(f"Too close to call. Flight B’s risk could be {abs(glo):.1f} points lower or {ghi:.1f} points higher than A’s (95% range).")
else:
    better = "A" if gap > 0 else "B"
    lower, upper = sorted([abs(glo), abs(ghi)])
    st.markdown(f"**Flight {better} has the lower estimated risk** by {abs(gap):.1f} percentage points "
                f"(95% range {lower:.1f} to {upper:.1f} points).")

# Show both estimates on the same probability scale.
chart_data = pd.DataFrame({"Flight": ["Flight A", "Flight B"], "Risk": risk, "Low": lo, "High": hi})
base = alt.Chart(chart_data).encode(
    y=alt.Y("Flight:N", title=None, axis=alt.Axis(labelFontSize=14, labelPadding=10)),
    color=alt.Color("Flight:N", legend=None, scale=alt.Scale(range=["#118778", "#4B75B3"])),
    tooltip=["Flight", alt.Tooltip("Risk:Q", format=".1%"),
             alt.Tooltip("Low:Q", format=".1%"), alt.Tooltip("High:Q", format=".1%")],
)
scale = alt.Scale(domain=[0, min(1.0, max(0.4, np.ceil(hi.max() * 10 + 0.3) / 10))])
axis = alt.Axis(format=".0%", tickCount=5, title=None)
line = base.mark_rule(strokeWidth=5, strokeCap="round").encode(
    x=alt.X("Low:Q", scale=scale, axis=axis), x2="High:Q")
dot = base.mark_circle(size=210, opacity=1, stroke="white", strokeWidth=2).encode(
    x=alt.X("Risk:Q", scale=scale, axis=axis))
st.altair_chart((line + dot).properties(height=108).configure_view(stroke=None), width="stretch")
st.caption("Each dot shows estimated risk. The line spans the middle 95% of estimates from 200 versions of the model trained on different samples of weeks. Live weather and flight status can change the odds.")

with st.expander("Is a higher fare worth it?"):
    st.write("Enter the two fares and what one disruption would cost you in time and money.")
    a, b, c = st.columns(3)
    fare_a = a.number_input("Flight A fare ($)", 0, 100000, 230, 5)
    fare_b = b.number_input("Flight B fare ($)", 0, 100000, 200, 5)
    loss = c.number_input("Disruption cost ($)", 0, 100000, 200, 10)
    diff = fare_b - fare_a + loss * gap / 100
    low, high = fare_b - fare_a + loss * np.array([glo, ghi]) / 100
    cheaper = "A" if fare_a < fare_b else "B"
    if loss == 0 or rows[0] == rows[1]:
        st.write("Both options cost the same." if fare_a == fare_b else
                 f"**Choose Flight {cheaper} for the lower fare.** The risk estimates add no cost difference here.")
    elif sparse:
        st.write("Too few comparable flights to recommend paying extra. Check the airline’s current schedule.")
    else:
        if glo > 0 or ghi < 0:
            safer = "A" if gap > 0 else "B"
            dollars(f"Flight {safer}’s lower risk is worth about **{money(abs(gap) * loss / 100)}** "
                    f"to you (95% range {money(min(abs(glo), abs(ghi)) * loss / 100)} to "
                    f"{money(max(abs(glo), abs(ghi)) * loss / 100)}).")
        if low <= 0 <= high:
            if fare_a == fare_b:
                st.write("**Either flight is reasonable.** With equal fares and similar risks, choose the time you prefer.")
            else:
                dollars(f"**Keep the cheaper fare on Flight {cheaper}.** The estimates don’t clearly justify "
                        f"paying {money(abs(fare_b - fare_a))} more.")
        else:
            winner = "A" if diff > 0 else "B"
            dollars(f"**Flight {winner} has the lower expected cost** by {money(abs(diff))} "
                    f"(95% range {money(min(abs(low), abs(high)))} to {money(max(abs(low), abs(high)))}).")
    st.caption("Expected cost = fare + estimated risk × disruption cost. The example assigns the same cost to a cancellation and a long delay.")

st.subheader("When should I check alternatives?")
st.write("Set the risk level at which you’d look for another flight. An alert is a reminder to check your options.")
threshold = st.slider("Alert when estimated risk reaches", 5, 50, 20, format="%d%%")
alerts = [f"Flight {letter}" for letter, p in zip("AB", risk) if p >= threshold / 100]
if sparse:
    st.write("**Check with the airline.** Too few past flights to rely on this alert for your trip.")
elif len(alerts) == 2:
    st.write("**Both flights trigger alerts.**")
elif alerts:
    st.write(f"**{alerts[0]} triggers an alert.**")
else:
    st.write("**Neither flight triggers an alert.**")
uncertain = [letter for letter, l, h in zip("AB", lo, hi) if l <= threshold / 100 <= h]
if uncertain and not sparse:
    who = "both flights" if len(uncertain) == 2 else f"Flight {uncertain[0]}"
    st.caption(f"The cutoff falls inside the 95% range for {who}. A different sample could change the alert.")

st.markdown("**How this rule performed on 142,859 flights in 2025**")
st.caption(r"This example puts a \$10 cost on a false alarm and \$40 on missing a disruption. That gives a starting cutoff of 10 ÷ (10 + 40) = 20%. Only the slider changes these test results.")
data = scores[scores.threshold == threshold].set_index("metric")
a, b, c = st.columns(3, border=True)
cost, recall, share = data.loc["Model cost"], data.loc["Recall"], data.loc["Alert rate"]
a.metric("Cost per flight", money(cost.value))
a.caption(f"95% range {money(cost.low)} to {money(cost.high)}".replace("$","\\$"))
b.metric("Flights flagged", f"{data.loc['Flagged','value']:,.0f}")
b.caption(f"{share.value:.1%} of flights · 95% range {share.low:.1%} to {share.high:.1%}")
c.metric("Disruptions caught (recall)", f"{recall.value:.1%}")
c.caption(f"95% range {recall.low:.1%} to {recall.high:.1%}")
baseline, gap_cost = data.loc["Route cost"], data.loc["Cost reduction"]
dollars(f"Using the destination’s past rate alone would cost **{money(baseline.value)}** per flight "
        f"(95% range {money(baseline.low)} to {money(baseline.high)}). "
        f"At {threshold}%, the model would cost **{money(gap_cost.value)} less per flight** "
        f"(95% range {money(gap_cost.low)} to {money(gap_cost.high)}).")
if gap_cost.low <= 0 <= gap_cost.high:
    st.caption("This range includes zero. The test does not clearly favor either rule at this cutoff.")
route_recall = data.loc["Route recall"]
st.caption(f"The route rule catches {route_recall.value:.1%} of disruptions "
           f"(95% range {route_recall.low:.1%} to {route_recall.high:.1%}) at this same cutoff.")
st.caption("Correct calls cost zero. The ranges come from 1,000 samples of whole weeks in 2025. These example costs don’t measure actual ticket savings.")

with st.expander("About the model and its limits"):
    st.write("The logistic regression uses the operating airline, destination, departure hour, month and weekday. Dates with the same month and weekday give the same estimate. It has no live weather or flight status.")
    st.write("Training used 336,386 flights from 2022 through 2024. Past flight counts match the route, airline and hour across all training dates. More weeks of comparable flights would help narrow the ranges.")
    st.write("In 2025, the model’s Brier score was 0.1381 (95% interval 0.1284 to 0.1480). The route benchmark scored 0.1457 (0.1354 to 0.1569). Lower scores mean more accurate probabilities.")
    st.caption("Source · U.S. Bureau of Transportation Statistics, Reporting Carrier On-Time Performance. [View data and notebooks](https://github.com/Zhengdao-Lu/ML-Prediction-Project)")
