# Marketpulse

A local marketing analytics workspace for Prasun Kumar Das’s Customer Personality Analysis project. The four views compare campaigns, identify profitable audiences, estimate individual response probabilities and project the effect of budget decisions.

![Campaign performance dashboard](screenshots/overview-1440.png)

## Start the dashboard

Tested with Python 3.14 on Windows. From the project directory, create an environment with `python -m venv .venv`. Activate it in PowerShell with `.\.venv\Scripts\Activate.ps1` or on macOS/Linux with `source .venv/bin/activate`.

```sh
pip install -r requirements.txt
streamlit run app.py
```

Run tests with `python -m pytest -q`. All data processing and modelling run locally.

## Dashboard

- **Campaign performance** pairs a focused offer with a six-campaign response ledger. Each tile in the scorecard represents one percentage point, rounded. The ledger gives measured rates and conversion counts. Filter customers, export the cohort, inspect purchase channels and spending, compare demographics, or search individual customer histories.
- **ROI by segment** compares financial outcomes under editable assumptions. Select an audience and offer, download the ledger, or inspect the cluster profiles, PCA projection, weights and diagnostic scores.
- **Response predictor** accepts a custom or recorded profile. Submit changes to get the latest-offer probability and the largest signed contributions. The evaluation panel includes threshold-sensitive metrics and held-out performance curves.
- **Budget simulator** allocates funds across two dimensions and compares the resulting scenario with equal and optimised allocations. The scenario CSV includes contacts, capacity, rates, cost, revenue, conversions and profit.

## Cohort and cleaning

The supplied tab-separated CSV contains 2,240 customers and 29 columns. There are zero duplicate source rows. Two birth years fall strictly before 1900 and one income exceeds $600,000. Retaining the customer born in 1900 yields **2,237 customers**, one more than the proposal’s estimate. The descriptive dataset imputes 24 missing incomes with the cleaned cohort median. The predictive pipeline restores missing incomes before partitioning the data.

Age is relative to 2014. Tenure runs from enrolment to the latest recorded enrolment, 29 June 2014. Dates use day-month-year. Total spending sums the six product categories over the recorded two-year period. Purchase totals sum web, catalogue and store counts. Website visits measure monthly engagement. Household children include teenagers. Previous acceptance counts cover the five earlier campaigns.

## Analytical methods

K-Means uses standardised income, age, total spending, total purchases, recency, household children and deal purchases. Product and channel components are excluded to avoid duplicating aggregates. All campaign responses are excluded. Ten initialisations and seed 42 make cluster assignments reproducible. Candidates 2–6 are compared using inertia, minimum group size and silhouette on a fixed sample of 1,000. Automatic selection picks the highest silhouette (0.309), yielding 1,294 light-spending families and 943 high-spending households. Names describe cluster averages. PCA projects these features into two dimensions.

Logistic regression uses age, income, household counts, education, marital status, six spending fields, channel and deal counts, recency, web visits and five previous acceptance indicators. The training pipeline fits median imputation, scaling and one-hot encoding, with support for unknown categories. The stratified 75/25 split holds out 560 customers, including 84 responders.

At threshold 0.50, accuracy was 0.8875, precision 0.7059, recall 0.4286 and F1 0.5333. ROC AUC was 0.9006 and average precision 0.6563. Customer-specific contributions are transformed features times coefficients in log-odds units. The intercept supplies the baseline. The study assumes behaviour was observed before the latest campaign. The source lacks event timestamps to verify that ordering or measure performance on a future campaign.

## Financial assumptions

Z_CostContact and Z_Revenue are constant at 3 and 11. These seed editable assumptions. Actual exposure and campaign-specific financial outcomes are unavailable. Every eligible customer counts as one historical contact per offer.

`ROI (%) = 100 × (conversions × revenue per conversion − contacts × cost per contact) / (contacts × cost per contact)`

Zero contact cost makes ROI undefined and pauses simulated delivery. Expected conversions may be fractional. Historical response rates describe associations and future returns may differ.

A scenario cell receives budget × segment share × campaign share. Each set of shares can total up to 100%. Contacts are rounded down and capped by population per segment and campaign. A customer can receive different offers. The comparison separates unallocated funds from assigned funds left after rounding and capacity limits. The baseline allocates equally across both axes. Optimisation holds campaign shares fixed and fills positive-margin segments in descending return per contact. Equal unit costs make this greedy allocation profit-maximising within each campaign cap.

## Project files

| File | Contents |
| --- | --- |
| app.py | Entry point, navigation, data cache |
| analytics.py | Data processing, clustering, response model, ROI and simulation |
| overview.py | Campaign analysis and customer explorer |
| workspaces.py | ROI, predictor and budget interfaces |
| ui.py and assets/styles.css | Chart styling and visual components |
| .streamlit/config.toml | Streamlit theme |
| requirements.txt | Python dependencies |
| tests/test_dashboard.py | Analytical and Streamlit interaction tests |
| screenshots/ | Overview at 1440, 1280 and 768 pixels |
| Project_Proposal.pdf and marketing_campaign.csv | Original project sources |

