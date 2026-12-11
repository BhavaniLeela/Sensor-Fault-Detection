
import pandas as pd

# Load the original testing dataset
df = pd.read_csv(
    "artifact/12_10_2026_16_07_29/data_ingestion/ingested/test.csv"
)

# Select 5 positive records
positive_samples = df[df["class"] == "pos"].sample(
    n=5,
    random_state=42
)

# Select 5 negative records
negative_samples = df[df["class"] == "neg"].sample(
    n=5,
    random_state=42
)

# Combine and shuffle the samples
sample = pd.concat([
    positive_samples,
    negative_samples
]).sample(
    frac=1,
    random_state=42
).reset_index(drop=True)

# Display actual labels
print("\nActual labels:")

for index, label in enumerate(sample["class"], start=1):
    print(f"Record {index}: {label}")

# Save actual labels for comparison
sample[["class"]].to_csv(
    "actual_labels.csv",
    index=False
)

# Remove target column before prediction
sample = sample.drop(columns=["class"])

# Save prediction input
sample.to_csv(
    "mixed_prediction_sample.csv",
    index=False
)

print("\nSample created successfully!")
print("File: mixed_prediction_sample.csv")
print("Total records: 10")
print("Actual positive records: 5")
print("Actual negative records: 5")
