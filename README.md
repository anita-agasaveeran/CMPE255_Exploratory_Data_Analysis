# CMPE 255: Exploratory Data Analysis, Data Preparation & AutoML

Assignment for CMPE 255 (Data Mining), SJSU, Fall 2026.

| Part | What | Status |
|---|---|---|
| **Part 1** | Manual + automated EDA, data cleaning and preparation, clustering, anomaly removal, imputation, feature engineering and selection, and AutoML (AutoViML) on a **tabular** and a **time-series** Kaggle dataset | Notebooks executed |
| **Part 2** | EDA done by an **AI data-analysis agent** instead of by hand | Notebook executed with `gpt-4o-mini` (13 agent calls, $0.014) |

## Video walkthroughs

| Video | Link |
|---|---|
| Part 1 (i), tabular (Hotel Bookings): code walkthrough + user journey | [Watch on Loom](https://www.loom.com/share/03293671497b456a9c906cd33a539087) |
| Part 1 (ii), time series (Property Sales): code walkthrough + user journey | [Watch on Loom](https://www.loom.com/share/b2c481b84c4f493593d3893635ef5b97) |
| Part 2, agentic EDA | [Watch on Loom](https://www.loom.com/share/66f64d7587734102859ee8be1a89187a) |

---

## Part 1

| | (i) Tabular | (ii) Time series |
|---|---|---|
| **Dataset** | [Hotel booking demand](https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand) (119,390 × 32) | [House Property Sales Time Series](https://www.kaggle.com/datasets/htagholdings/property-sales) (29,580 sales, 2007–2019) |
| **Task** | Classify whether a booking is canceled | Forecast next week's median house price |
| **Notebook** | [`hotel_bookings_eda_prep_automl.ipynb`](part1/tabular_hotel_bookings/hotel_bookings_eda_prep_automl.ipynb) | [`property_sales_eda_prep_automl.ipynb`](part1/timeseries_property_sales/property_sales_eda_prep_automl.ipynb) |
| **Open in Colab** | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/anita-agasaveeran/CMPE255_Exploratory_Data_Analysis/blob/main/part1/tabular_hotel_bookings/hotel_bookings_eda_prep_automl.ipynb) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/anita-agasaveeran/CMPE255_Exploratory_Data_Analysis/blob/main/part1/timeseries_property_sales/property_sales_eda_prep_automl.ipynb) |

### What each notebook covers

| Assignment step | Tabular: Hotel Bookings | Time series: Property Sales |
|---|---|---|
| **a) EDA and visualisation** | Schema and missingness audit, impossible values, **systematic leakage scan** (finds `required_car_parking_spaces` and the suspect `country`), **duplicate analysis** (duplicates are mostly cancelled group blocks), distributions, cancellation drivers, seasonality, countries, Spearman correlations | Coverage over time, price distributions, trend and volume, sales seasonality, postcode × year heatmap, STL decomposition, ADF stationarity tests, ACF/PACF, cross-check against the publisher's moving average |
| **Auto-EDA** | AutoViz | AutoViz |
| **b) Cleaning** | Drop duplicate rows, outcome and leaky columns, zero-guest bookings; normalise categories; ID columns → categorical. **Sensitivity checks** measure what the split strategy, deduplication and leaky features each do to the score | Implausible bedroom counts; transaction price anomalies judged against the **same postcode × type × bedrooms and quarter**, with thresholds learned on training years (a postcode-blind rule would have deleted 683 genuine luxury sales); irregular dates → weekly series |
| **Imputation** | Rule-based fills plus an **empirical comparison** of global median, group median and **KNN** for price | **KNN classifier** for bedrooms; empirical comparison of four methods for missing weeks, restricted to **causal** ones, because the filled values feed lag features |
| **Anomaly elimination** | IQR (shown to be too aggressive) vs **Isolation Forest** (removed, train only) | Modified z-score (transactions) + Isolation Forest cross-check; **robust STL residuals** (weekly series, train only) |
| **Clustering** | K-Means guest segments (elbow + silhouette) → new feature | K-Means postcodes by price-growth trajectory → cluster-level lag features |
| **Feature engineering** | Stay length, party size, price per person, booking history, top-N country and agent, … | Relative lags (1–52 weeks), momentum, volatility, volume, unit-price and cluster signals, calendar |
| **Feature selection** | Quasi-constant, correlation redundancy, mutual information vs a **random-probe noise floor** | **Permutation importance over time-ordered CV folds** vs a random-probe noise floor; the feature set (all / above noise / top 5 / top 10) is **chosen by time-ordered CV error** |
| **c) AutoML** | AutoViML × 4 model families (linear, random forest, XGBoost, CatBoost) + ensemble members vs scikit-learn baselines | AutoViML × 4 model families + ensemble members vs naive forecasting baselines, then a **2013–2019 walk-forward** with **Diebold-Mariano tests** (Holm-adjusted) and block-bootstrap confidence intervals |

Leakage is prevented throughout. Everything learned from data (imputers, scalers, anomaly detectors, clusters, feature selection) is fit on the **training split only**. **Both notebooks use a chronological split** (train on the past, test on later data), and the time-series features only use information from earlier weeks.

### Headline results

All numbers are on held-out test data the models never saw.

**Hotel cancellations** (17,544 deduplicated test bookings arriving 2 May – 31 Aug 2017; trained on earlier arrivals)

| Model | Balanced accuracy | ROC AUC |
|---|---|---|
| Majority-class baseline | 0.500 | n/a |
| Logistic regression baseline | 0.677 | 0.769 |
| AutoViML Linear | 0.647 | 0.719 |
| AutoViML Random Forest | 0.688 | 0.755 |
| AutoViML XGBoost | 0.702 | **0.777** |
| **AutoViML CatBoost** | **0.702** | 0.777 |

These numbers are deliberately lower than a naive setup. On the training period, the sensitivity checks show that a random split with duplicates kept scores **0.955 ROC AUC**, against **0.856** for the honest chronological split. Removing the leaky parking and suspect country features costs another 0.04. The test period is also harder: its cancellation rate is 34.7%, against 25.7% in training.

**Weekly median house price.** Holdout: 110 observed test weeks, May 2017 to Jul 2019.

| Model | Holdout MAE | Holdout MAPE |
|---|---|---|
| Naive (last week) | $36,129 | 5.43% |
| MA-13 (best naive baseline) | $30,597 | 4.58% |
| AutoViML XGBoost | $32,076 | 4.81% |
| AutoViML Linear | $31,516 | 4.79% |
| AutoViML Random Forest | $28,870 | 4.35% |
| **AutoViML CatBoost** | **$28,684** | **4.32%** |

**Walk-forward check.** Each year from 2013 to 2019 (331 weeks), the models are retrained on all earlier weeks and forecast that year. Only **AutoViML Random Forest** beats MA-13 significantly: its MAE is $1,541 lower (95% CI $720–$2,569, Holm-adjusted p = 0.002), and it wins in all 7 years. The CatBoost gain ($1,359) is not significant after correction (p = 0.053). Linear ties with MA-13, and XGBoost is significantly *worse*.

**Interpretation.**

* **Hotel cancellations.** The honest model reaches ROC AUC 0.78 on later bookings. It is trained chronologically, on deduplicated data, without columns that are only known after arrival.
  * That is well below the 0.9+ often quoted for this dataset. Those scores come from random splits, duplicate rows and leaky features, and the sensitivity checks reproduce them (0.955).
  * AutoViML's best models beat logistic regression only modestly (+0.025 balanced accuracy), mainly by catching more cancellations.
  * Their top features match the EDA: lead time, booking channel, previous cancellations and special requests.
* **House prices.** Weekly median prices are mostly noise around a slow trend.
  * "Same as last week" is the worst forecast.
  * A 13-week average is hard to beat.
  * AutoViML's tree ensembles improve on it by about 5%. Across 2013–2019 that gain is statistically significant only for Random Forest.

### Running the notebooks

**Colab (recommended):** click a badge above. The first cell installs the pinned packages and restarts the runtime once. Then choose *Runtime → Run all*. Data is loaded from this repo automatically.

**Locally (Python 3.12):**

```bash
python -m venv .venv && source .venv/bin/activate
```

```bash
pip install -r part1/requirements.txt
```

```bash
jupyter lab
```

> **Version pins matter.** AutoViML 0.2.2 breaks with scikit-learn ≥ 1.4, IPython ≥ 9, NumPy 2 and setuptools ≥ 81. See [`part1/requirements.txt`](part1/requirements.txt) for details.
> Also note that importing AutoViz switches matplotlib to a non-interactive backend, so the notebooks re-enable `%matplotlib inline` right after importing it.

### Repository layout

```
data/
  hotel_bookings.csv
  property_sales/raw_sales.csv, ma_lga_12345.csv
  student_grade_ses_dataset.csv           # Part 2
part1/
  requirements.txt
  tabular_hotel_bookings/hotel_bookings_eda_prep_automl.ipynb
  timeseries_property_sales/property_sales_eda_prep_automl.ipynb
part2/
  requirements.txt                        # separate env from Part 1
  student_agentic_eda.ipynb
guidelines/                               # assignment instructions
```

### Use of AI tools

I used a coding agent (Claude Code) throughout this assignment:

* **Building the notebooks.** It scaffolded all three notebooks, worked out the library version pins that AutoViML 0.2.2 needs, and executed the Part 1 notebooks to check that every cell runs and every plot renders.
* **Fixing the first designs.** Reviewing the first results showed several methodological problems, which were then fixed:
  * a random train/test split
  * duplicate rows and leaky features in the hotel data
  * a postcode-blind anomaly rule
  * a non-causal imputation
  * an unstable feature-selection step
* **Debugging Part 2.** It found and patched three bugs in `ai-data-science-team`. I ran Part 2 on Colab with my own OpenAI key.
* **Drafting the writing.** It drafted the observations, conclusions and reflections from the executed outputs, re-checking every number against the data with pandas. I reviewed and edited them.

Each notebook has a "How this notebook was built" note with the details.

---

## Part 2: Agentic EDA

| | |
|---|---|
| **Tool** | [business-science/ai-data-science-team](https://github.com/business-science/ai-data-science-team) (from the course slides): specialised LangChain/LangGraph agents that take natural-language instructions, choose tools or write and run pandas/plotly code, and explain the results |
| **Dataset** | [`student_grade_ses_dataset.csv`](data/student_grade_ses_dataset.csv): 12,025 students × 29 columns (socio-economic status, study habits, attendance, grades) |
| **Question** | What drives student performance, and which students are at risk? |
| **Notebook** | [`student_agentic_eda.ipynb`](part2/student_agentic_eda.ipynb) · [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/anita-agasaveeran/CMPE255_Exploratory_Data_Analysis/blob/main/part2/student_agentic_eda.ipynb) |

**Agent workflow:** EDA Tools Agent (overview, statistics, missingness, Sweetviz) → Data Cleaning Agent (writes and runs a cleaning function) → EDA Tools Agent on the cleaned data (correlation funnel for at-risk students) → Data Visualization Agent → Pandas Data Analyst (multi-agent wrangling + charts) → Feature Engineering Agent. The notebook then **independently re-checks the agents' claims with plain pandas**, shows a run log of every prompt with its runtime and token cost, and compares agentic EDA with the manual EDA from Part 1.

**What the run showed.** All numbers were checked independently with pandas in the notebook's section 7.

* **The agents were right whenever they quoted a tool's output directly:** missing-value percentages, group means and the tables the wrangling agent produced.
* **They were wrong in ways that would be easy to miss:**
  * The statistics summary invented most of the numeric ranges (for example, it gave final grades as 45.8 to 94.8; the real range is 2.8 to 100).
  * One chart was silently replaced by an unrelated fallback chart while the run was logged as successful.
  * A grouped bar chart hid half of its bars.
  * A correlation chart dropped the sign and included a target-derived column.
* **No agent noticed leakage on its own.** The correlation funnel ranked the target's own derived columns as the top "drivers" of being at risk.

On the data itself:

* Final grades rise steadily with family income (62.1 for Low to 76.4 for High), and previous-year grade is the strongest predictor (r = 0.51).
* `at_risk_flag` is exactly `final_grade_pct < 40` (219 students). These students barely differ from the rest on any recorded attribute, which suggests their very low grades come from something the dataset doesn't capture, or from data problems.

**Running it:** an LLM is required. The default is OpenAI `gpt-4o-mini` (the library's default): add `OPENAI_API_KEY` as a Colab secret, or export it locally. A free local model via Ollama also works. Without a key, the notebook still runs its non-agent parts. Install into a **separate environment** from Part 1 with `pip install -r part2/requirements.txt`.

**Library bugs patched in the notebook:** version 0.0.0.9017 has three bugs that break agents in normal use:

- Agents given `user_instructions` hit an `AttributeError`.
- The visualisation agent's retry path hits an `re.error`.
- If LLM-written code calls `print()`, the library pastes the agent's full output table (millions of tokens) into its fix-the-code prompt, and OpenAI rejects it with a 429 *request too large* error.

All three are patched at runtime in section 0.1, with an explanation.
