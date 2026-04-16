import pandas as pd
import pickle
import shap
import lime
import lime.lime_tabular
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score

# STEP 1: Load data
df = pd.read_csv("../data/dataset.csv")

# STEP 2: Prepare data
X = df.drop("target", axis=1)
y = df["target"]

X = pd.get_dummies(X, drop_first=True)

# STEP 3: Load model
with open("../models/model.pkl", "rb") as f:
    model = pickle.load(f)

# STEP 4: Feature Importance
print("\nFeature Importance:")
for name, val in zip(X.columns, model.feature_importances_):
    print(name, ":", val)

plt.barh(X.columns, model.feature_importances_)
plt.title("Feature Importance")
plt.show()

# STEP 5: SHAP Explanation
import shap
explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X)

print("\nShowing SHAP summary plot...")
shap.summary_plot(shap_values, X)

# STEP 6: LIME Explanation
explainer_lime = lime.lime_tabular.LimeTabularExplainer(
    training_data=X.values,
    feature_names=X.columns,
    class_names=["0", "1"],
    mode="classification"
)

exp = explainer_lime.explain_instance(
    X.iloc[0].values,
    model.predict_proba
)

print("\nLIME Explanation for first sample:")
print(exp.as_list())

# STEP 7: Bias Check (Gender)

# Add predictions
df["prediction"] = model.predict(X)

print("\nAccuracy by Gender:")
for gender in df["gender"].unique():
    group = df[df["gender"] == gender]
    acc = accuracy_score(group["target"], group["prediction"])
    print(gender, ":", acc)

print("\nPositive Prediction Rate:")
for gender in df["gender"].unique():
    group = df[df["gender"] == gender]
    rate = group["prediction"].mean()
    print(gender, ":", rate)

print("\n--- Mitigation: Removing gender feature ---")

# Remove gender column
X_no_gender = X.drop("gender_Male", axis=1)

# Train new model
from sklearn.ensemble import RandomForestClassifier

model2 = RandomForestClassifier()
model2.fit(X_no_gender, y)

# New predictions
df["prediction_new"] = model2.predict(X_no_gender)

print("\nNew Accuracy by Gender:")

for gender in df["gender"].unique():
    group = df[df["gender"] == gender]
    acc = accuracy_score(group["target"], group["prediction_new"])
    print(gender, ":", acc)