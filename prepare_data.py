from pathlib import Path

import joblib
import pandas as pd
from sklearn.preprocessing import MinMaxScaler


# ============================================================
# 1. Read raw data
# ============================================================
DATA_PATH = "data/data_raw/table8_original.csv"

df = pd.read_csv(DATA_PATH)

features = [
    "Cutting_Speed",
    "Feed_Rate",
    "Depth_of_Cut"
]

target = "Surface_Roughness"

required_columns = ["Run"] + features + [target]

if list(df.columns) != required_columns:
    raise ValueError(
        f"Invalid column structure.\n"
        f"Expected: {required_columns}\n"
        f"Found: {list(df.columns)}"
    )

if len(df) != 27:
    raise ValueError(f"Data must have 27 rows, found {len(df)} rows.")

if df[required_columns].isna().sum().sum() != 0:
    raise ValueError("Data contains missing values.")

if df["Run"].duplicated().any():
    raise ValueError("Duplicate runs found.")

if df.duplicated(features).any():
    raise ValueError("Duplicate DOE combinations found.")


# ============================================================
# 2. Split train, validation and test
# ============================================================
train_runs = [
    1, 2, 3, 5, 7, 9, 10, 11, 12, 14,
    15, 18, 19, 22, 23, 24, 25, 26, 27
]

val_runs = [4, 16, 17, 21]

test_runs = [6, 8, 13, 20]

all_selected_runs = set(train_runs + val_runs + test_runs)

if all_selected_runs != set(df["Run"]):
    raise ValueError("Run lists do not cover exactly 27 experiments.")

if (
    set(train_runs) & set(val_runs)
    or set(train_runs) & set(test_runs)
    or set(val_runs) & set(test_runs)
):
    raise ValueError("Data splits have overlapping Runs.")


train_df = df[df["Run"].isin(train_runs)].copy()
val_df = df[df["Run"].isin(val_runs)].copy()
test_df = df[df["Run"].isin(test_runs)].copy()


# ============================================================
# 3. Split X and y
# ============================================================
X_train = train_df[features].to_numpy()
y_train = train_df[[target]].to_numpy()

X_val = val_df[features].to_numpy()
y_val = val_df[[target]].to_numpy()

X_test = test_df[features].to_numpy()
y_test = test_df[[target]].to_numpy()


# ============================================================
# 4. Normalize - fit only on training data
# ============================================================
x_scaler = MinMaxScaler(feature_range=(-1, 1))
y_scaler = MinMaxScaler(feature_range=(-1, 1))

X_train_norm = x_scaler.fit_transform(X_train)
y_train_norm = y_scaler.fit_transform(y_train)

X_val_norm = x_scaler.transform(X_val)
y_val_norm = y_scaler.transform(y_val)

X_test_norm = x_scaler.transform(X_test)
y_test_norm = y_scaler.transform(y_test)


# ============================================================
# 5. Save normalized data
# ============================================================
output_dir = Path("data/data_processed")
output_dir.mkdir(parents=True, exist_ok=True)


def save_split(name, raw_df, X_norm, y_norm):
    output_df = raw_df.copy()

    output_df["Cutting_Speed_Norm"] = X_norm[:, 0]
    output_df["Feed_Rate_Norm"] = X_norm[:, 1]
    output_df["Depth_of_Cut_Norm"] = X_norm[:, 2]
    output_df["Surface_Roughness_Norm"] = y_norm[:, 0]

    output_df.to_csv(
        output_dir / f"{name}.csv",
        index=False
    )


save_split("train", train_df, X_train_norm, y_train_norm)
save_split("validation", val_df, X_val_norm, y_val_norm)
save_split("test", test_df, X_test_norm, y_test_norm)


# Save scalers for prediction
joblib.dump(
    {
        "x_scaler": x_scaler,
        "y_scaler": y_scaler,
        "features": features,
        "target": target
    },
    output_dir / "scalers.joblib"
)


# Save mapping of Run to split
split_map = {}

for run in train_runs:
    split_map[run] = "Training"

for run in val_runs:
    split_map[run] = "Validation"

for run in test_runs:
    split_map[run] = "Testing"

manifest_df = df.copy()
manifest_df["Dataset_Split"] = manifest_df["Run"].map(split_map)

manifest_df.to_csv(
    output_dir / "split_manifest.csv",
    index=False
)


# ============================================================
# 6. Verify results
# ============================================================
print("Data preparation successful.")
print(f"X_train: {X_train_norm.shape}")
print(f"y_train: {y_train_norm.shape}")
print(f"X_val:   {X_val_norm.shape}")
print(f"y_val:   {y_val_norm.shape}")
print(f"X_test:  {X_test_norm.shape}")
print(f"y_test:  {y_test_norm.shape}")

print("\nX_train normalized:")
print(X_train_norm)

print("\ny training range:")
print("Min:", y_train.min())
print("Max:", y_train.max())