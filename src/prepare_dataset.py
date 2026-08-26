import pandas as pd

# Load the large original dataset
input_file = "dataset/original_dataset/real_phishing_dataset.csv"

data = pd.read_csv(input_file)

print("Original dataset loaded!")
print("Number of emails:", len(data))
print("Original columns:", data.columns.tolist())

# Keep only the columns we need
data = data[["Email Text", "Email Type"]]

# Rename columns to match our project
data = data.rename(columns={
    "Email Text": "email_text",
    "Email Type": "label"
})

# Convert labels
data["label"] = data["label"].replace({
    "Safe Email": "Safe",
    "Phishing Email": "Phishing"
})

# Remove empty emails
data = data.dropna(subset=["email_text", "label"])

# Remove duplicate emails
data = data.drop_duplicates(subset=["email_text"])

# Save the prepared dataset
output_file = "dataset/phishing_emails.csv"

data.to_csv(output_file, index=False)

print("\nDataset preparation completed!")
print("Final number of emails:", len(data))

print("\nLabel distribution:")
print(data["label"].value_counts())

print("\nSaved to:", output_file)