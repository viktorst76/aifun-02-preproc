import pandas as pd
from sklearn.preprocessing import MinMaxScaler, StandardScaler, RobustScaler


def apply_min_max_scaling(df, columns):
    df_min_max_scaled = df.copy()
    scaler = MinMaxScaler()
    scaled_columns = [f"{column}_min_max" for column in columns]
    df_min_max_scaled[scaled_columns] = scaler.fit_transform(df[columns])
    return df_min_max_scaled


def apply_standard_scaling(df, columns):
    df_standard_scaled = df.copy()
    scaler = StandardScaler()
    scaled_columns = [f"{column}_standard" for column in columns]
    df_standard_scaled[scaled_columns] = scaler.fit_transform(df[columns])
    return df_standard_scaled


def apply_robust_scaling(df, columns):
    df_robust_scaled = df.copy()
    scaler = RobustScaler()
    scaled_columns = [f"{column}_robust" for column in columns]
    df_robust_scaled[scaled_columns] = scaler.fit_transform(df[columns])
    return df_robust_scaled


# Example data
data = {
    'feature1': [1, 2, 3, 4, 5],
    'feature2': [10, 20, 30, 40, 50],
    'feature3': [100, 200, 300, 400, 500]
}
df = pd.DataFrame(data)

# Apply the scaling functions to the dataset
df_min_max_scaled = apply_min_max_scaling(df, ['feature1', 'feature2', 'feature3'])
df_standard_scaled = apply_standard_scaling(df, ['feature1', 'feature2', 'feature3'])
df_robust_scaled = apply_robust_scaling(df, ['feature1', 'feature2', 'feature3'])

print("Min-Max Scaled Data:")
print(df_min_max_scaled)
print("\nStandard Scaled Data:")
print(df_standard_scaled)
print("\nRobust Scaled Data:")
print(df_robust_scaled)
