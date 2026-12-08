import pandas as pd


def impute_missing_values(df):
    df['A'] = df['A'].fillna(df['A'].mean())
    df['B'] = df['B'].fillna(df['B'].median())
    df['C'] = df['C'].fillna(df['C'].mode()[0])
    return df


# Example data
data = {
    'A': [1, 2, None, 4],
    'B': [5, None, 7, 8],
    'C': ['cat', None, 'dog', 'dog']
}
df = pd.DataFrame(data)

# Apply the function to the dataset
df_imputed = impute_missing_values(df)
print(df_imputed)
