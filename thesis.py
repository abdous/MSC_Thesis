import kagglehub
import pandas as pd
import numpy as np

# Loading , cleaning, and merging datasets
path = kagglehub.dataset_download(
    "berkeleyearth/climate-change-earth-surface-temperature-data"
)
temperature_df = pd.read_csv(f"{path}/GlobalLandTemperaturesByCountry.csv")
temperature_df["dt"] = pd.to_datetime(temperature_df["dt"])
temperature_df["Year"] = temperature_df["dt"].dt.year
annual_temp = (
    temperature_df.groupby(["Country", "Year"])["AverageTemperature"]
    .mean()
    .reset_index()
)

gdp_file = "bfa4ff1c-044f-4563-a806-34fc584a9932_Data.csv"
gdp_raw_data = pd.read_csv(gdp_file, na_values="..")
year_cols = [c for c in gdp_raw_data.columns if "[YR" in c]
id_cols = ["Country Name", "Country Code", "Series Name"]
gdp_long_format = gdp_raw_data.melt(
    id_vars=id_cols, value_vars=year_cols, var_name="Year", value_name="GDP"
)
gdp_long_format["Year"] = gdp_long_format["Year"].str.extract(r"(\d+)").astype(int)
gdp_long_format["GDP"] = pd.to_numeric(gdp_long_format["GDP"], errors="coerce")
gdp_long_format = gdp_long_format[
    gdp_long_format["Series Name"] == "GDP per capita (constant 2015 US$)"
]

merged_master_df = pd.merge(
    annual_temp,
    gdp_long_format,
    left_on=["Country", "Year"],
    right_on=["Country Name", "Year"],
    how="inner",
)
master_df = merged_master_df.drop(columns=["Country Name"]).dropna(
    subset=["AverageTemperature", "GDP"]
)

# Econometric Variables Construction
# Data sorting since we will be doing time series operations (shifts)
master_df = master_df.sort_values(["Country", "Year"])

# Temperature anomaly (Demeaning removes permanent country-specific climate traits)
master_df["Temp_anomaly"] = master_df.groupby("Country")[
    "AverageTemperature"
].transform(lambda x: x - x.mean())

# Log GDP per capita (Standard in macro to linearize exponential growth)
master_df["log_GDP"] = np.log(master_df["GDP"])

# Horizons Local Projections: We will create target variables for each horizon (h=0 to h=10)

max_h = 10  # Horizon: this determines How many years after the shock do we look at the impact? (0 = immediate, 10 = 10 years later)

for h in range(max_h + 1):
    # Local Projection: log(GDP at t+h) - log(GDP at t-1)
    # This measures the cumulative effect of a shock at time 't'
    # .shift(-h) looks forward h years
    # .shift(1) looks at the year before the shock baseline
    master_df[f"target_h{h}"] = (
        master_df.groupby("Country")["log_GDP"].shift(-h)
        - master_df.groupby("Country")["log_GDP"].shift(1)
    ) * 100  # Multiply by 100 to express in percentage points for easier interpretation

# Data Quality Check: Print summary statistics and check for missing values

num_countries = master_df["Country"].nunique()
year_range = f"{master_df['Year'].min()} - {master_df['Year'].max()}"

print(f"Dataset covers {num_countries} countries from {year_range}")
print("\n--------------------- Summary Statistics for LP Targets ---------------------")
# Checking for target_h0 (Immediate impact) and target_h10 (10-year impact)
print(master_df[[f"target_h{h}" for h in [0, 5, 10]]].describe())
