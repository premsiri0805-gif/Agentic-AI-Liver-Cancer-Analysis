
import sqlite3
import pandas as pd
from sklearn.model_selection import train_test_split

# Read original patient records
conn = sqlite3.connect("liver_cancer.db")

df = pd.read_sql_query(
    """
    SELECT * FROM clinical_patients
    WHERE anonymized_patient_id NOT LIKE 'HCC-SYN-%'
    """,
    conn
)

conn.close()

print("Original patients:", len(df))

if len(df) != 93:
    raise ValueError("Expected exactly 93 original patients.")

# Split into 83 training and 10 testing patients
train_df, test_df = train_test_split(
    df,
    test_size=10,
    random_state=42,
    shuffle=True
)

# Save separately without changing the database
train_df.to_csv("train_patients.csv", index=False)
test_df.to_csv("test_patients.csv", index=False)

print("Training patients:", len(train_df))
print("Testing patients:", len(test_df))
print("Total:", len(train_df) + len(test_df))
print("Files saved successfully!")
