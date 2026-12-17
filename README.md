# ML-Prediction-Project
# Boston Logan Flight Disruption Predictor

## The Question

Using only information available at booking, how accurately can we predict whether a domestic flight from Boston Logan will be canceled or depart at least 30 minutes late?

This project focuses on predicting flight disruptions. The results do not establish what causes them.

## Data

The data comes from the U.S. Bureau of Transportation Statistics (BTS) and includes scheduled domestic flights departing from Boston Logan International Airport.

- [2022–2024 Boston Departures (CSV)](https://raw.githubusercontent.com/Zhengdao-Lu/ML-Prediction-Project/main/bos_departures_2022_2024.csv) — 420,483 flights
- [2025 Boston Departures (CSV)](https://raw.githubusercontent.com/Zhengdao-Lu/ML-Prediction-Project/main/bos_departures_2025.csv) — 142,859 flights

## Models

- **Baseline:** Historical disruption rate by destination.
- **Model 1:** Logistic Regression.
- **Model 2:** Gradient-Boosted Decision Trees.
- **Features:** Airline, destination, scheduled departure hour, month and day of the week.
- **Validation:** Three-fold time-ordered cross-validation.

## Metrics

Both models were evaluated on the same 2025 flights. A lower Brier score and a higher ROC AUC indicate better performance.

| Model | Brier Score | 95% Confidence Interval | ROC AUC |
|---|---|---|---|
| Route Average | 0.1457 | 0.1354–0.1569 | 0.5381 |
| Logistic Regression | 0.1381 | 0.1284–0.1480 | 0.6728 |
| Gradient-Boosted Trees | 0.1369 | 0.1275–0.1465 | 0.6782 |

I chose logistic regression for the dashboard because it performed better in all three cross-validation periods, although boosted trees performed slightly better in 2025.

## Streamlit

Select a destination, travel date, airline and departure time to compare two flights. The dashboard displays the predicted disruption risk with a 95% uncertainty interval.

https://zhengdao-lu-ml-prediction-project-app-pz44jp.streamlit.app/

## Video

(https://youtu.be/qhEhXBj5_8w)
