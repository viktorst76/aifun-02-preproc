import pandas as pd


def group_rare_categories(df, column, threshold):
    counts = df[column].value_counts()
    rare_categories = counts[counts < threshold].index
    df[column] = df[column].replace(rare_categories, 'Other')
    return df


def one_hot_encode(df, column):
    return pd.get_dummies(df, columns=[column], dtype=int)


# Example data
data = {'color': ['red', 'blue', 'green', 'blue', 'red', 'yellow', 'green']}
df = pd.DataFrame(data)

# Apply the functions to the dataset
df = group_rare_categories(df, 'color', 2)
df_encoded = one_hot_encode(df, 'color')
print(df_encoded)
