import numpy as np
import pandas as pd

np.random.seed(42)
n_samples = 2500

hubs = ["Saharanpur", "Jodhpur", "Channapatna", "Kashmir", "Kerala"]
woods = ["Sheesham", "Teak", "Mango Wood", "Rosewood", "Pine"]
categories = ["Wall Decor", "Furniture", "Sculptures", "Kitchenware", "Toys"]
grades = ["Artisan-Standard", "Master-Crafted", "Heritage-Antique"]
destinations = ["USA", "UK", "Germany", "UAE", "Australia", "Japan"]
ports = ["Nhava Sheva", "Mundra", "Chennai", "ICD Tughlakabad"]
shipping_modes = ["Sea Freight", "Air Freight"]

data = {
    "consignment_id": [f"EXP-WOOD-{1000+i}" for i in range(n_samples)],
    "export_date": pd.date_range(
        start="2022-01-01", periods=n_samples, freq="D"
    ).values[:n_samples],
    "craft_hub": np.random.choice(hubs, n_samples, p=[0.3, 0.25, 0.2, 0.15, 0.1]),
    "wood_type": np.random.choice(woods, n_samples),
    "product_category": np.random.choice(categories, n_samples),
    "craftsmanship_grade": np.random.choice(
        grades, n_samples, p=[0.5, 0.35, 0.15]
    ),
    "destination_country": np.random.choice(destinations, n_samples),
    "unit_weight_kg": np.round(np.random.uniform(0.5, 45.0, n_samples), 2),
    "quantity": np.random.randint(10, 500, n_samples),
    "port_of_shipment": np.random.choice(ports, n_samples),
    "shipping_mode": np.random.choice(shipping_modes, n_samples, p=[0.8, 0.2]),
}

df = pd.DataFrame(data)

# Derive declared value based on realistic weight, wood type, and grade
wood_multiplier = {
    "Rosewood": 2.5,
    "Teak": 2.0,
    "Sheesham": 1.5,
    "Mango Wood": 1.1,
    "Pine": 0.8,
}
grade_multiplier = {
    "Heritage-Antique": 3.0,
    "Master-Crafted": 1.8,
    "Artisan-Standard": 1.0,
}

base_price = (
    df["wood_type"].map(wood_multiplier)
    * df["craftsmanship_grade"].map(grade_multiplier)
    * (df["unit_weight_kg"] * 8)
)
df["declared_value_usd"] = np.round(
    df["quantity"] * base_price * np.random.uniform(0.8, 1.2, n_samples), 2
)

# Target variable for classification (Delay risk)
prob_delay = (
    (df["shipping_mode"] == "Sea Freight").astype(int) * 0.2
    + (df["declared_value_usd"] > 15000).astype(int) * 0.3
    + np.random.uniform(0, 0.3, n_samples)
)
df["delay_status"] = (prob_delay > 0.45).astype(int)

df.to_csv("indian_wooden_handicrafts_export.csv", index=False)
print("Dataset created successfully! Shape:", df.shape)