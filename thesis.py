import kagglehub
import pandas as pd
import numpy as np


# LOAD & PREPARE TEMPERATURE DATA (BERKELEY EARTH)


path = kagglehub.dataset_download(
    "berkeleyearth/climate-change-earth-surface-temperature-data"
)

df = pd.read_csv(f"{path}/GlobalLandTemperaturesByCountry.csv")

# Convert date and extract year
df["dt"] = pd.to_datetime(df["dt"])
df["Year"] = df["dt"].dt.year

# Convert monthly → annual average temperature
annual_temp = df.groupby(["Country", "Year"])["AverageTemperature"].mean().reset_index()


# LOAD & PREPARE GDP DATA (WORLD BANK)


gdp_file = "bfa4ff1c-044f-4563-a806-34fc584a9932_Data.csv"
gdp_raw = pd.read_csv(gdp_file, na_values="..")

# Identify year columns
year_cols = [c for c in gdp_raw.columns if "[YR" in c]
id_cols = ["Country Name", "Country Code", "Series Name"]

# Convert wide to long format
gdp_long = gdp_raw.melt(
    id_vars=id_cols, value_vars=year_cols, var_name="Year", value_name="GDP"
)

# Clean year column
gdp_long["Year"] = gdp_long["Year"].str.extract(r"(\d+)").astype(int)

# Ensure GDP numeric
gdp_long["GDP"] = pd.to_numeric(gdp_long["GDP"], errors="coerce")

# Keep only GDP per capita series (VERY IMPORTANT)
gdp_long = gdp_long[gdp_long["Series Name"] == "GDP per capita (constant 2015 US$)"]


# MERGE DATASETS


master_df = pd.merge(
    annual_temp,
    gdp_long,
    left_on=["Country", "Year"],
    right_on=["Country Name", "Year"],
    how="inner",
)

# Clean columns
master_df = master_df.drop(columns=["Country Name"])
master_df = master_df.dropna(subset=["AverageTemperature", "GDP"])


# CONSTRUCT ECONOMETRIC VARIABLES  ← YOUR BLOCK GOES HERE


# Sort panel properly first
master_df = master_df.sort_values(["Country", "Year"])

# Temperature anomaly (demeaned by country)
master_df["Temp_anomaly"] = master_df.groupby("Country")[
    "AverageTemperature"
].transform(lambda x: x - x.mean())

# Log GDP per capita
master_df["log_GDP"] = np.log(master_df["GDP"])

# GDP growth (log difference)
master_df["GDP_growth"] = master_df.groupby("Country")["log_GDP"].diff()


# DIAGNOSTICS


num_countries = master_df["Country"].nunique()
year_range = f"{master_df['Year'].min()} - {master_df['Year'].max()}"

print(f"Dataset covers {num_countries} countries from {year_range}")
print(master_df.groupby("Country")["Year"].count().describe())
