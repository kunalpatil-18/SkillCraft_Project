import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import folium

# Load dataset
df = pd.read_csv("US_Accidents_March23.csv")

print("✅ Data Loaded Successfully!")
print("Rows:", df.shape[0], " Columns:", df.shape[1])

# Convert Start_Time to datetime
df["Start_Time"] = pd.to_datetime(df["Start_Time"], errors="coerce")
df["Hour"] = df["Start_Time"].dt.hour

# ---------------- Step 1: Accidents by Weather ----------------
plt.figure(figsize=(10,6))
sns.countplot(x="Weather_Condition", data=df, order=df["Weather_Condition"].value_counts().head(10).index)
plt.xticks(rotation=45)
plt.title("Top 10 Weather Conditions during Accidents")
plt.savefig("accidents_by_weather.png")
plt.show()

# ---------------- Step 2: Accidents by Severity ----------------
plt.figure(figsize=(7,5))
sns.countplot(x="Severity", data=df, palette="coolwarm")
plt.title("Accidents by Severity Level")
plt.savefig("accidents_by_severity.png")
plt.show()

# ---------------- Step 3: Accidents by Hour ----------------
plt.figure(figsize=(10,6))
sns.histplot(df["Hour"].dropna(), bins=24, kde=False, color="red")
plt.title("Accidents by Hour of Day")
plt.xlabel("Hour of Day")
plt.ylabel("Number of Accidents")
plt.savefig("accidents_by_hour.png")
plt.show()

# ---------------- Step 4: Accident Hotspot Map ----------------
if "Start_Lat" in df.columns and "Start_Lng" in df.columns:
    m = folium.Map(location=[37.0902, -95.7129], zoom_start=4)

    for i, row in df.head(200).iterrows():  # first 200 accidents
        folium.CircleMarker(
            location=[row["Start_Lat"], row["Start_Lng"]],
            radius=2,
            color="red",
            fill=True,
            fill_color="red"
        ).add_to(m)

    m.save("accidents_map.html")
    print("✅ Accident Hotspot Map saved as accidents_map.html")

print("✅ Task 4 Completed: Charts & Map saved!")
