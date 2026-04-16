import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import pickle

# STEP 1: Load data
df = pd.read_csv("../data/dataset.csv")

# STEP 2: Separate input and output
X = df.drop("target", axis=1)
y = df["target"]

# STEP 3: Convert text to numbers
X = pd.get_dummies(X, drop_first=True)

# STEP 4: Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# STEP 5: Train model
model = RandomForestClassifier()
model.fit(X_train, y_train)


# STEP 6: Save model
with open("../models/model.pkl", "wb") as f:
    pickle.dump(model, f)

print("Model trained and saved!")