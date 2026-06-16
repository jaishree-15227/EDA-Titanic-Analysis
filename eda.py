import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
data = pd.read_csv("titanic.csv")

# Display basic information
print("\nDataset Information:")
print(data.info())

# Statistical summary
print("\nStatistical Summary:")
print(data.describe())

# Missing values
print("\nMissing Values:")
print(data.isnull().sum())

# -------------------------
# Age Distribution
# -------------------------
plt.figure(figsize=(8,5))

sns.histplot(
    data["Age"],
    bins=20,
    kde=True
)

plt.title("Age Distribution")

plt.show()

# -------------------------
# Survival Count
# -------------------------
plt.figure(figsize=(6,5))

sns.countplot(
    x="Survived",
    data=data
)

plt.title("Survival Count")

plt.show()

# -------------------------
# Gender Distribution
# -------------------------
plt.figure(figsize=(6,5))

sns.countplot(
    x="Sex",
    data=data
)

plt.title("Gender Distribution")

plt.show()

# -------------------------
# Box Plot
# -------------------------
plt.figure(figsize=(8,5))

sns.boxplot(
    x="Survived",
    y="Age",
    data=data
)

plt.title("Age vs Survival")

plt.show()

# -------------------------
# Correlation Heatmap
# -------------------------

numeric_data = data.select_dtypes(include=['number'])

plt.figure(figsize=(10,7))

sns.heatmap(
    numeric_data.corr(),
    annot=True,
    cmap="coolwarm"
)

plt.title("Correlation Heatmap")

plt.show()