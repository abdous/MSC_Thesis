import pandas as pd
import numpy as np
from sklearn.linear_model import LassoCV
from sklearn.preprocessing import StandardScaler
import statsmodels.api as sm
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA


# Loading and reshaping the dataset(even though most of it is been done in a separate file.)
df = pd.read_csv("9b6b7ced-2efe-4085-8172-20af602ce2a6_Data.csv")
df = df.dropna(subset=["Country Code"])
id_vars = ["Country Name", "Country Code", "Series Name", "Series Code"]
year_cols = [c for c in df.columns if "[" in c]

df_long = df.melt(
    id_vars=id_vars, value_vars=year_cols, var_name="Year_Raw", value_name="Value"
)
df_long["Year"] = df_long["Year_Raw"].str.extract(r"(\d+)").astype(int)
df_long["Value"] = pd.to_numeric(df_long["Value"], errors="coerce")

df_final = df_long.pivot_table(
    index=["Country Code", "Year"], columns="Series Name", values="Value"
).reset_index()
df_final.columns = [
    c.replace(" ", "_")
    .replace("(", "")
    .replace(")", "")
    .replace("%", "pct")
    .replace(",", "")
    for c in df_final.columns
]

# Merging and creating key variables
temp_df = pd.read_csv("temp.csv")
paper_df = pd.merge(
    temp_df,
    df_final,
    left_on=["Country Code", "Year"],
    right_on=["Country_Code", "Year"],
    how="left",
)

paper_df = paper_df[paper_df["Year"] >= 1980].copy()
paper_df["Temp_anomaly"] = paper_df.groupby("Country Code")[
    "AverageTemperature"
].transform(lambda x: x - x.mean())
paper_df["log_GDP"] = np.log(paper_df["GDP"])
paper_df["GDP_growth"] = paper_df.groupby("Country Code")["log_GDP"].diff()

# Lagging controls up to 2 lags
macro_cols = [c for c in df_final.columns if c not in ["Country_Code", "Year"]]
missing_ratio = paper_df[macro_cols].isna().mean()
base_controls = missing_ratio[missing_ratio < 0.5].index.tolist()

for col in base_controls:
    paper_df[f"{col}_lag1"] = paper_df.groupby("Country Code")[col].shift(1)
    paper_df[f"{col}_lag2"] = paper_df.groupby("Country Code")[col].shift(2)

all_controls = (
    base_controls
    + [f"{c}_lag1" for c in base_controls]
    + [f"{c}_lag2" for c in base_controls]
)

# Cleaning and preparing the final dataset for analysis
main_clean = paper_df.dropna(
    subset=["GDP_growth", "Temp_anomaly"] + all_controls
).copy()

print("\n------------ DATA SELECTION WORKFLOW ------------")
print(f"Total Countries in Starting Dataset: {paper_df['Country Code'].nunique()}")
print(f"Total Countries in Final Clean Sample: {main_clean['Country Code'].nunique()}")
print(f"Total Observations (N) for Regression: {len(main_clean)}")
print(f"Time Range: {main_clean['Year'].min()} - {main_clean['Year'].max()}")

# Fixed Effects and Clustering Setup
country_fe = pd.get_dummies(main_clean["Country Code"], drop_first=True, dtype=float)
year_fe = pd.get_dummies(main_clean["Year"], drop_first=True, dtype=float)
clusters = main_clean["Country Code"]
Y = main_clean["GDP_growth"]

# Centering controls by country for PCA and Lasso
centered_controls = []
for col in all_controls:
    main_clean[f"{col}_c"] = main_clean.groupby("Country Code")[col].transform(
        lambda x: x - x.mean()
    )
    centered_controls.append(f"{col}_c")

# Summary statistics for key variables
summary_vars = pd.concat([Y, main_clean["Temp_anomaly"]], axis=1)
summary_vars.columns = ["GDP_Growth", "Temp_anomaly"]
table_1 = summary_vars.describe().T[["mean", "std", "min", "max", "count"]]
print("\n------------ SUMMARY STATISTICS ------------")
print(table_1.round(4))

# Baseline OLS with all controls
X_ols = sm.add_constant(
    pd.concat(
        [main_clean["Temp_anomaly"], main_clean[all_controls], country_fe, year_fe],
        axis=1,
    )
)
ols_res = sm.OLS(Y, X_ols).fit(cov_type="cluster", cov_kwds={"groups": clusters})

# Factor Model PCA
scaler = StandardScaler()
X_pca_scaled = scaler.fit_transform(main_clean[centered_controls])
pca = PCA(n_components=5)
factors = pca.fit_transform(X_pca_scaled)

# Scree plot to show variance explained by PCA components
plt.figure(figsize=(6, 4))
plt.plot(range(1, 6), np.cumsum(pca.explained_variance_ratio_), marker="o")
plt.xlabel("Number of Factors")
plt.ylabel("Cumulative Explained Variance")
plt.title("Scree Plot: PCA Component Selection")
plt.grid(True)
plt.show()

X_fact = sm.add_constant(
    pd.concat(
        [
            main_clean["Temp_anomaly"],
            pd.DataFrame(factors, index=main_clean.index),
            country_fe,
            year_fe,
        ],
        axis=1,
    )
)
pca_res = sm.OLS(Y, X_fact).fit(cov_type="cluster", cov_kwds={"groups": clusters})

# Double-Lasso Variable Selection
lasso_y = LassoCV(cv=5, max_iter=50000).fit(X_pca_scaled, Y)
lasso_d = LassoCV(cv=5, max_iter=50000).fit(X_pca_scaled, main_clean["Temp_anomaly"])

idx_y = np.where(lasso_y.coef_ != 0)[0]
idx_d = np.where(lasso_d.coef_ != 0)[0]
selected_indices = np.union1d(idx_y, idx_d)
selected_vars = [centered_controls[i] for i in selected_indices]

print("\n------------ LASSO SELECTION STATS ------------")
print(f"Variables predicting GDP (Y): {len(idx_y)}")
print(f"Variables predicting Temp Shock (D): {len(idx_d)}")
print(f"Total Unique variables selected (Union): {len(selected_vars)}")

X_ds = sm.add_constant(
    pd.concat(
        [main_clean["Temp_anomaly"], main_clean[selected_vars], country_fe, year_fe],
        axis=1,
    )
)
ds_res = sm.OLS(Y, X_ds).fit(cov_type="cluster", cov_kwds={"groups": clusters})

# Visualization of Temperature Anomalies and GDP Growth
plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
plt.hist(main_clean["Temp_anomaly"], bins=40, color="skyblue", edgecolor="black")
plt.title("Distribution of Temperature Anomalies")
plt.subplot(1, 2, 2)
avg_temp = main_clean.groupby("Year")["Temp_anomaly"].mean()
plt.plot(avg_temp.index, avg_temp.values, color="red", linewidth=2)
plt.title("Global Average Temp Anomaly Over Time")
plt.tight_layout()
plt.show()


# Robustness checks for the main results
print("\n------------ ROBUSTNESS CHECKS ------------")

# Balanced Panel
counts = main_clean.groupby("Country Code")["Year"].transform("count")
max_years = counts.max()
balanced_df = main_clean[counts == max_years]
Y_bal = balanced_df["GDP_growth"]
X_bal = sm.add_constant(
    pd.concat(
        [
            balanced_df["Temp_anomaly"],
            pd.get_dummies(balanced_df["Country Code"], drop_first=True, dtype=float),
            pd.get_dummies(balanced_df["Year"], drop_first=True, dtype=float),
        ],
        axis=1,
    )
)
bal_res = sm.OLS(Y_bal, X_bal).fit(
    cov_type="cluster", cov_kwds={"groups": balanced_df["Country Code"]}
)
print(
    f"Balanced Panel Coeff: {bal_res.params['Temp_anomaly']:.4f} (N={len(balanced_df)})"
)

# Additional PCA Factors (10 instead of 5) for checking if results are sensitive to number of factors
pca_10 = PCA(n_components=10)
factors_10 = pca_10.fit_transform(X_pca_scaled)
X_pca10 = sm.add_constant(
    pd.concat(
        [
            main_clean["Temp_anomaly"],
            pd.DataFrame(factors_10, index=main_clean.index),
            country_fe,
            year_fe,
        ],
        axis=1,
    )
)
pca10_res = sm.OLS(Y, X_pca10).fit(cov_type="cluster", cov_kwds={"groups": clusters})
print(f"PCA (10 Factors) Coeff: {pca10_res.params['Temp_anomaly']:.4f}")

# The Jackknife Distribution of Coefficients (Leave-One-Country-Out)
countries = main_clean["Country Code"].unique()
jackknife_coefs = []
for c in countries:
    mask = main_clean["Country Code"] != c
    # Use OLS version of Double-Lasso selection for speed
    X_jk = sm.add_constant(
        pd.concat(
            [
                main_clean.loc[mask, "Temp_anomaly"],
                main_clean.loc[mask, selected_vars],
                pd.get_dummies(
                    main_clean.loc[mask, "Country Code"], drop_first=True, dtype=float
                ),
                pd.get_dummies(
                    main_clean.loc[mask, "Year"], drop_first=True, dtype=float
                ),
            ],
            axis=1,
        )
    )
    res = sm.OLS(Y[mask], X_jk).fit()
    jackknife_coefs.append(res.params["Temp_anomaly"])

plt.figure(figsize=(6, 4))
plt.hist(jackknife_coefs, bins=15, color="lightgreen", edgecolor="black")
plt.axvline(
    ds_res.params["Temp_anomaly"], color="red", linestyle="--", label="Main Result"
)
plt.title("The Jackknife Distribution of Coefficients")
plt.xlabel("Coefficient Value")
plt.legend()
plt.show()

# The Placebo Test (Lead of Temp Shock)
main_clean["Temp_lead"] = main_clean.groupby("Country Code")["Temp_anomaly"].shift(-1)
placebo_data = main_clean.dropna(subset=["Temp_lead"])
Y_pl = placebo_data["GDP_growth"]
X_pl = sm.add_constant(
    pd.concat(
        [
            placebo_data["Temp_lead"],
            pd.get_dummies(placebo_data["Country Code"], drop_first=True, dtype=float),
            pd.get_dummies(placebo_data["Year"], drop_first=True, dtype=float),
        ],
        axis=1,
    )
)
pl_res = sm.OLS(Y_pl, X_pl).fit(
    cov_type="cluster", cov_kwds={"groups": placebo_data["Country Code"]}
)
print(
    f"6.4 Placebo (Lead) Coeff: {pl_res.params['Temp_lead']:.4f} | p-value: {pl_res.pvalues['Temp_lead']:.4f}"
)

from sklearn.linear_model import ElasticNetCV, Lasso

# The adaptive methods (Lasso and Elastic Net)
print("\n------------ SELECTED ADAPTIVE MODELS ------------")

# Getting the intial weights
from sklearn.linear_model import Ridge

ridge = Ridge(alpha=0.1).fit(X_pca_scaled, Y)
weights = 1.0 / (np.abs(ridge.coef_) + 1e-5)

# Adaptive Lasso
X_adaptive = X_pca_scaled / weights
alasso_cv = LassoCV(cv=5, max_iter=50000).fit(X_adaptive, Y)
idx_alasso = np.where(alasso_cv.coef_ != 0)[0]
selected_alasso = [centered_controls[i] for i in idx_alasso]

X_al = sm.add_constant(
    pd.concat(
        [main_clean["Temp_anomaly"], main_clean[selected_alasso], country_fe, year_fe],
        axis=1,
    )
)
al_res = sm.OLS(Y, X_al).fit(cov_type="cluster", cov_kwds={"groups": clusters})

# Adaptive Elastic Net
aenet_cv = ElasticNetCV(l1_ratio=0.5, cv=5, max_iter=50000).fit(X_adaptive, Y)
idx_aenet = np.where(aenet_cv.coef_ != 0)[0]
selected_aenet = [centered_controls[i] for i in idx_aenet]

X_ae = sm.add_constant(
    pd.concat(
        [main_clean["Temp_anomaly"], main_clean[selected_aenet], country_fe, year_fe],
        axis=1,
    )
)
ae_res = sm.OLS(Y, X_ae).fit(cov_type="cluster", cov_kwds={"groups": clusters})


# Comparing all models in a final summary table
print("\n------------ FINAL MODEL COMPARISON ------------")
print(
    f"1: OLS Baseline:    Coeff: {ols_res.params['Temp_anomaly']:.4f} | t: {ols_res.tvalues['Temp_anomaly']:.2f}"
)
print(
    f"2: Factor Model:    Coeff: {pca_res.params['Temp_anomaly']:.4f} | t: {pca_res.tvalues['Temp_anomaly']:.2f}"
)
print(
    f"3: Double-Lasso:    Coeff: {ds_res.params['Temp_anomaly']:.4f} | t: {ds_res.tvalues['Temp_anomaly']:.2f}"
)
print(
    f"4: Adaptive Lasso:    Coeff: {al_res.params['Temp_anomaly']:.4f} | t: {al_res.tvalues['Temp_anomaly']:.2f}"
)
print(
    f"5: Adaptive E-Net:    Coeff: {ae_res.params['Temp_anomaly']:.4f} | t: {ae_res.tvalues['Temp_anomaly']:.2f}"
)

## Additional Scree Plot for PCA with all 60 controls
scaler = StandardScaler()
X_pca_scaled = scaler.fit_transform(main_clean[centered_controls])
pca = PCA().fit(X_pca_scaled)
cum_var = np.cumsum(pca.explained_variance_ratio_)

plt.figure(figsize=(7, 4), dpi=120)
x_range = range(1, 61)

# Cumulative variance line plot
plt.plot(
    x_range,
    cum_var,
    marker="o",
    markersize=4,
    color="#1f77b4",
    linewidth=2,
    label="Cumulative Explained Variance",
)


plt.bar(
    x_range,
    pca.explained_variance_ratio_,
    alpha=0.3,
    color="gray",
    label="Variance Explained by Each Component",
)

plt.axhline(y=0.9, color="red", linestyle="--", alpha=0.6, label="Threshold 90%")

# choice of the 5 factors based on the scree plot
plt.axvline(x=5, color="green", linestyle=":", linewidth=2)
plt.annotate(
    f"Choix : 5 Facteurs\n({cum_var[4]*100:.1f}% variance)",
    xy=(5, cum_var[4]),
    xytext=(12, 0.4),
    arrowprops=dict(facecolor="black", shrink=0.05, width=1, headwidth=5),
)


plt.title("PCA Analysis: Selection of the Number of Components", fontsize=14, pad=15)
plt.xlabel("Number of Principal Components", fontsize=12)
plt.ylabel("Proportion of Explained Variance", fontsize=12)
plt.xticks(np.arange(0, 65, 5))
plt.ylim(0, 1.05)
plt.grid(True, linestyle="--", alpha=0.5)
plt.legend(loc="lower right", frameon=True)

plt.tight_layout()
plt.show()
