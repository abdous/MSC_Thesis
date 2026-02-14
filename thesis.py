import kagglehub
import pandas as pd

# Load latest version of berkeleyearth climate change dataset from Kaggle
path = kagglehub.dataset_download(
    "berkeleyearth/climate-change-earth-surface-temperature-data"
)
df = pd.read_csv(f"{path}/GlobalLandTemperaturesByCountry.csv")
# print("Loaded dataset from path:", df.head())
# print("Loaded dataset from path:", df.info())
# since the dataset is monthly, have to convert the date column to datetime format and then extract the year for analysis
df["dt"] = pd.to_datetime(df["dt"])
df["Year"] = df["dt"].dt.year
# Calculate the average temperature per Country per Year
annual_temp = df.groupby(["Country", "Year"])["AverageTemperature"].mean().reset_index()
print(annual_temp.head())


# Load data - na_values='..' handles the World Bank's missing data marker
gdp_file = "bfa4ff1c-044f-4563-a806-34fc584a9932_Data.csv"
gdp_raw = pd.read_csv(gdp_file, na_values="..")

# Automatically find all year columns and prevents indicator names from being treated as data values
year_cols = [c for c in gdp_raw.columns if "[YR" in c]
id_cols = ["Country Name", "Country Code", "Series Name"]

# Melt only the year columns into a 'long' format
gdp_long = gdp_raw.melt(
    id_vars=id_cols, value_vars=year_cols, var_name="Year", value_name="GDP"
)

# Clean the Year column to be just the number (e.g., 1960)
gdp_long["Year"] = (
    gdp_long["Year"].str.extract(r"(\d+)").astype(float)
)  # the The r"(\d+)" is used to removes a SyntaxWarning

# Ensure GDP is numeric by removing any ... strings that may have been coerced to NaN
gdp_long["GDP"] = pd.to_numeric(gdp_long["GDP"], errors="coerce")

print("Reshaped GDP Data:")
print(gdp_long.head())
