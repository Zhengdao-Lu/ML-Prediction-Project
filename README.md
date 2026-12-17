# ML-Prediction-Project
# Boston Logan Flight Disruption Predictor

## The Question

Using only information available at booking, how accurately can we predict whether a domestic flight from Boston Logan will be canceled or depart at least 30 minutes late?

This project focuses on predicting flight disruptions. The results do not establish what causes them.

## Data

The dataset contains 420,483 domestic departures from Boston Logan between 2022 and 2024. I used 80% for training and 20% for testing, then evaluated both models on 142,859 flights from 2025.

- [2022–2024 Data Source — Bureau of Transportation Statistics](https://transtats.bts.gov/PREZIP/)
- [2025 Data Source](https://mathvsvibes.com/data/ep-01/)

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

Video coming soon.


---

Zhengdao Lu | ECON 3916 Final Project | Northeastern University
