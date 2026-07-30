from sklearn.ensemble import GradientBoostingClassifier, RandomForestRegressor
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    mean_absolute_error,
    r2_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder

# Prepare Categorical and Numerical Features
cat_cols = [
    "craft_hub",
    "wood_type",
    "product_category",
    "craftsmanship_grade",
    "destination_country",
    "port_of_shipment",
    "shipping_mode",
]
num_cols = ["unit_weight_kg", "quantity", "month"]

# One-Hot Encoding
encoder = OneHotEncoder(sparse_output=False, drop="first")
encoded_cat = encoder.fit_transform(df[cat_cols])
encoded_cat_df = pd.DataFrame(
    encoded_cat, columns=encoder.get_feature_names_out(cat_cols)
)

X = pd.concat([df[num_cols].reset_index(drop=True), encoded_cat_df], axis=1)

# -------------------------------------------------------------
# TASK 1: Export Value Regression
# -------------------------------------------------------------
y_reg = df["declared_value_usd"]
X_train_r, X_test_r, y_train_r, y_test_r = train_test_split(
    X, y_reg, test_size=0.2, random_state=42
)

reg_model = RandomForestRegressor(n_estimators=100, random_state=42)
reg_model.fit(X_train_r, y_train_r)

y_pred_r = reg_model.predict(X_test_r)
print("\n--- REGRESSION MODEL PERFORMANCE ---")
print("R² Score:", round(r2_score(y_test_r, y_pred_r), 4))
print("MAE (USD):", round(mean_absolute_error(y_test_r, y_pred_r), 2))

# -------------------------------------------------------------
# TASK 2: Shipment Delay Risk Classification
# -------------------------------------------------------------
y_clf = df["delay_status"]
X_train_c, X_test_c, y_train_c, y_test_c = train_test_split(
    X, y_clf, test_size=0.2, random_state=42, stratify=y_clf
)

clf_model = GradientBoostingClassifier(n_estimators=100, random_state=42)
clf_model.fit(X_train_c, y_train_c)

y_pred_c = clf_model.predict(X_test_c)
print("\n--- CLASSIFICATION MODEL PERFORMANCE ---")
print("Accuracy:", round(accuracy_score(y_test_c, y_pred_c), 4))
print("\nClassification Report:\n", classification_report(y_test_c, y_pred_c))