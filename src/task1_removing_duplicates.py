from math import ceil

import pandas as pd


def remove_duplicates(df):
    return df.drop_duplicates()


def drop_missing_data(df, threshold=0.5):
    min_non_missing = ceil(df.shape[1] * threshold)
    return df.dropna(thresh=min_non_missing)


# Example data
data = {
    'A': [1, 2, 2, 4, None],
    'B': [5, 6, 6, None, None],
    'C': [9, 10, 10, None, None]
}
df = pd.DataFrame(data)

# Apply the functions to the dataset
df_cleaned = remove_duplicates(df)
df_cleaned = drop_missing_data(df_cleaned, threshold=0.5)
print(df_cleaned)
