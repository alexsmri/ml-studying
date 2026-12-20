# Orbit — A synthetic mobile-game analytics challenge

## Scenario

You are the first machine learning engineer at Orbit, a fictional international mobile game where users create 3D avatars, visit virtual rooms, chat and make friends. The studio acquires players through paid advertising, organic discovery, referrals and creator campaigns. It wants to predict early inactivity and engagement, improve onboarding, and understand acquisition economics.

The dataset contains 20,000 unique player registrations over six months (January 1–June 29, 2026), across 12 countries. Every player has a full 30-day observation horizon. **All rows, costs, behaviour and geographic relationships are simulated.** None of the numbers describe a real studio, country population or player. The simulation includes correlated variables, unobserved player traits, noisy outcomes, potential nonlinear interactions and changes across cohorts; no latent variables or true simulation parameters appear in the CSV. The file is intentionally clean so that you can focus on analysis and modelling before tackling messy event logs.

## Prediction timeline

Day 1 = the player's first 24 hours after registration. Days 2 and 3 are the next two 24-hour windows. Make your prediction at the end of day 3, using only the registration attributes and activities observed through that point.

- Days 1–3: observation / feature window (available at prediction time).
- Days 4–10: seven-day churn outcome window.
- Days 4–30: future engagement and monetization outcome window.

`churn_d4_d10 = 1` means the player had **no active day** in days 4–10 inclusive. This is a practical inactivity definition, not permanent departure. Some early churners return later. Day 4–30 metrics intentionally EXCLUDE days 1–3.

**Leakage warning:** all columns containing `_d4_` describe the future. Do not feed any of them to a model making predictions at the end of day 3. In particular, `active_days_d4_d10` defines the churn label exactly. Also exclude `player_id` from inputs. `signup_date` is appropriate for cohort analysis and time splitting; use any derived calendar features cautiously.

## Data dictionary

Every CSV row represents one player. Dates use ISO YYYY-MM-DD. Monetary variables are in fictional euros, minutes are an aggregate of session time, and binary fields are coded 0/1.

### Registration and acquisition — available at signup

| Column | Type | Meaning |
|---|---|---|
| `player_id` | String | Unique synthetic player identifier; not a feature. |
| `signup_date` | Date | Player's signup cohort date. |
| `country` | Category | Germany, United States, United Kingdom, France, Brazil, India, Mexico, Philippines, Indonesia, Poland, Vietnam or Canada. |
| `acquisition_channel` | Category | Organic, Meta Ads, TikTok Ads, Google Ads, Referral or Creator Campaign. |
| `platform` | Category | Android or iOS. |
| `device_tier` | Ordered category | Low, Mid or High hardware tier. |
| `preferred_language_supported` | Binary | 1 if the UI supports the player's preferred language. |
| `onboarding_variant` | Category | Classic or Guided; randomly assigned at signup in the simulation. |
| `acquisition_cost_eur` | Float | Synthetic attributed paid acquisition cost for the player; zero for organic and referral in this simplified model. |

### Early activity — available at the end of day 3

| Column | Type | Meaning |
|---|---|---|
| `tutorial_completed_d1_d3` | Binary | Whether the tutorial was completed during the first three days. |
| `active_days_d1_d3` | Integer 1–3 | Number of days with at least one session. |
| `sessions_d1` | Integer | Sessions on day 1; signup guarantees at least one. |
| `sessions_d2` | Integer | Sessions on day 2. |
| `sessions_d3` | Integer | Sessions on day 3. |
| `session_minutes_d1_d3` | Float | Total time spent in sessions over days 1–3. |
| `last_active_day_d1_d3` | Integer 1–3 | Last day with any activity during the feature window. |
| `rooms_visited_d1_d3` | Integer | Number of room visits (not necessarily distinct rooms). |
| `chat_messages_d1_d3` | Integer | Messages sent. |
| `friends_added_d1_d3` | Integer | New friends added. |
| `avatar_customized_d1_d3` | Binary | Whether the player's avatar was customized. |
| `crashes_d1_d3` | Integer | App crashes recorded during early activity. |
| `avg_load_time_seconds_d1_d3` | Float | Average loading time in seconds. |
| `purchase_revenue_eur_d1_d3` | Float | Early in-app purchase revenue attributed to the player. |

Some early activity columns intentionally contain redundant information: for example, daily sessions can reconstruct active days and the last active day. This is common in aggregated product analytics; investigate the implication for multicollinearity, model coefficients and feature importance.

### Future outcomes — never use as predictors at the end of day 3

| Column | Type | Meaning |
|---|---|---|
| `churn_d4_d10` | Binary | 1 = no activity in days 4–10; primary classification target. |
| `active_days_d4_d10` | Integer 0–7 | Active days in the seven-day churn window. |
| `active_days_d4_d30` | Integer 0–27 | Active days over the full future window. |
| `sessions_d4_d30` | Integer | Total number of future sessions. |
| `session_minutes_d4_d30` | Float | Total future engagement minutes; a possible regression target. |
| `purchase_revenue_eur_d4_d30` | Float | Future purchase revenue. |
| `ad_revenue_eur_d4_d30` | Float | Future advertising revenue. |
| `total_revenue_eur_d4_d30` | Float | Sum of the previous two revenue fields; not lifetime value or profit. |

## Suggested practical challenges

### 1. Explore the data
- What is the overall churn rate? How does it vary across acquisition channels, countries and onboarding variants?
- Compare descriptive distributions and correlations for early activity. Examine the covariance matrix of numerical features and identify redundant columns.
- Which features have heavy tails? Consider whether a log1p transform would make regression easier.
- Build cohort plots. Do early and later signup cohorts look different?

### 2. Linear regression and statistical inference
- Predict `session_minutes_d4_d30` from early engagement using OLS. Start with one variable, then add additional features.
- Implement the normal equations, residual variance, coefficient covariance, standard errors, t-tests and R² yourself using NumPy/SciPy. Use a least-squares solver as a numerical reference.
- Compare in-sample and held-out R². Inspect residuals: future minutes are nonnegative, zero-inflated and skewed. Investigate whether classical OLS inference assumptions are plausible; try heteroskedasticity-robust or bootstrap standard errors as a stretch task.
- Test whether loading time or early social interaction is associated with future engagement after controlling for other observed attributes. Do not interpret ordinary regression coefficients causally.

### 3. Logistic regression
- Predict `churn_d4_d10` using logistic regression. Begin with a few raw numerical features, then add categorical attributes via one-hot encoding (omit a reference category for unregularized inference).
- Derive and implement the binary cross-entropy, gradient, and, for the unregularized MLE, Hessian-based standard errors and approximate Wald p-values. Compare your estimates with an established unregularized implementation.
- Compare a model with and without country, social activity or technical-friction features using held-out metrics; optionally use a nested likelihood-ratio test on the training sample under its standard assumptions.

### 4. Decision trees and Random Forest (today's main challenge)
- Implement a small classification tree from scratch: candidate feature thresholds, Gini impurity, weighted impurity reduction, recursion, maximum depth and minimum leaf size. Start with a numerical subset; use an established implementation for larger experiments.
- Train a shallow and deep tree. Compare training and validation performance across depth and inspect their rules.
- Implement bootstrapping and feature subsampling in a simple random forest, then compare against a library implementation. Investigate tree correlation and the impact of number of trees and leaf size.
- Evaluate out-of-bag estimates on the training set if supported, then compare with chronological validation. Inspect permutation importance on held-out data; correlated features may share importance.

### 5. Neural networks
- Build a PyTorch MLP using numerical scaling and categorical encoding. Use BCEWithLogitsLoss for churn, not MSE, and evaluate probabilities with a sigmoid.
- Compare initialization, dropout, normalization and architecture with validation data. Fix the model selection criteria in advance.
- Compare logistic regression, a single tree, Random Forest and your MLP using the same features and split. There is no guarantee that the more complex model wins.

### 6. Future engagement and revenue
- Train a model to predict active days or future session minutes. Compare against a simple cohort mean baseline; evaluate MAE, RMSE and R².
- Derive a binary future-purchase label from whether future purchase revenue is positive. Try a two-stage revenue model: purchase probability multiplied by predicted purchase amount conditional on purchase. Keep all future outcome columns out of the inputs.
- Calculate observed 30-day revenue including day 1–3 purchases and day 4–30 total revenue. Note that early ad revenue is not recorded, so this is not complete 30-day total revenue. Compare this observed revenue against acquisition cost by channel and cohort; do not call the difference profit or true lifetime value.

### 7. A/B testing and causal reasoning
- `onboarding_variant` was randomly assigned in this fictional experiment. Estimate the intention-to-treat difference in churn rates between Guided and Classic, with a confidence interval and a two-sided test. Repeat for tutorial completion as a separate outcome.
- Test balance in baseline attributes. Investigate whether the effect differs for players whose preferred language is supported; treat subgroup findings as exploratory unless pre-specified and appropriately tested.
- Do not adjust for tutorial completion or other post-assignment activity if your goal is the total causal effect of the onboarding variant. These may be mediators. Associations with friends or crashes do not by themselves establish causal effects.

## Evaluation protocol

1. Use a stratified random split only as a preliminary experiment. For a realistic benchmark, split by signup cohort; fit preprocessing only on training data. For example, for churn use January–April 20 as training, May 1–20 as validation, and June 1–29 as final test. These gaps give the seven-day outcome window time to mature before the next cohort. For day-30 targets, an example of a stricter prospective split is January–March as training, May 1–15 as validation, and June 15–29 as testing.
2. Define a simple baseline (majority class or overall churn probability). For regression use the training mean and median as baselines for squared and absolute error.
3. For classification report ROC-AUC, precision/recall, PR-AUC and log loss or Brier score; inspect calibration. Pick any decision threshold using validation data only. Keep the final test set untouched until model selection is complete.
4. Check performance by country, acquisition channel and cohort. Don't assume predictions are equally reliable across smaller groups. Any geographic patterns are fictional simulation artifacts.
5. Optional: use paired bootstrap confidence intervals on held-out players for differences in performance; if you introduce repeated events, resample at player or appropriate cluster level.

## Stretch question: turn predictions into decisions

Imagine Orbit can send an optional retention offer, at a known simulated cost. Use predicted churn risk as one input into a hypothetical expected-value calculation. The dataset does NOT include randomized retention offers or intervention-response labels. An estimated probability of churn is not a probability that an offer will work. You must simulate intervention effectiveness or propose a separate randomized experiment to estimate it. Clearly distinguish simulated business assumptions from model results.

## Loading the file

```python
import pandas as pd

df = pd.read_csv('Orbit_Social_Game_Player_Data.csv',
                 parse_dates=['signup_date'])
print(df.shape)
print(df.dtypes)

# Candidate inputs (still need encoding and feature selection):
future = [c for c in df.columns if '_d4_' in c]
X = df.drop(columns=['player_id', 'signup_date', *future])
y = df['churn_d4_d10']
```

This guide deliberately does not reveal feature effects, the generating equations, fitted models, or benchmark scores. Discover them through your own experiments; the data is a learning sandbox, not evidence about real mobile-game users.
