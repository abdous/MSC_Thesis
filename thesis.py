import kagglehub
import pandas as pd

# Download latest version
path = kagglehub.dataset_download(
    "berkeleyearth/climate-change-earth-surface-temperature-data"
)
# Load the data into a pandas DataFrame
df = pd.read_csv(f"{path}/GlobalLandTemperaturesByCountry.csv")
# print("Loaded dataset from path:", df.head())
# print("Loaded dataset from path:", df.info())
# since the dataset is monthly, have to convert the date column to datetime format and then extract the year for analysis
df["dt"] = pd.to_datetime(df["dt"])
df["Year"] = df["dt"].dt.year
# Calculate the average temperature per Country per Year
annual_temp = df.groupby(["Country", "Year"])["AverageTemperature"].mean().reset_index()
print(annual_temp.head(10))
