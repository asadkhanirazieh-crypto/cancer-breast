import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer

# Load Breast Cancer Dataset
data = load_breast_cancer()

# Create DataFrame
df = pd.DataFrame(data.data, columns=data.feature_names)
df["target"] = data.target

# Display dataset information
print("Breast Cancer Dataset")
print("---------------------")
print("Number of samples:", df.shape[0])
print("Number of features:", len(data.feature_names))

print("\nClass Distribution:")
print(df["target"].value_counts())

# Plot class distribution
df["diagnosis"] = df["target"].map({
    0: "Malignant",
    1: "Benign"
})
df["diagnosis"] = df["target"].map({
    0: "Malignant",
    1: "Benign"
})

df["diagnosis"].value_counts().plot(kind="bar")

plt.title("Breast Cancer Diagnosis Distribution")
plt.xlabel("Diagnosis")
plt.ylabel("Number of Samples")
plt.tight_layout()

plt.savefig("cancer_distribution.png")
print("Chart saved successfully!")
