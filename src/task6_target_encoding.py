import pandas as pd


def target_encode_smoothing(df, column, target, k):
    global_mean = df[target].mean()
    stats = df.groupby(column)[target].agg(['count', 'mean'])
    smooth = (stats['count'] * stats['mean'] + k * global_mean) / (stats['count'] + k)
    df[f'{column}_encoded'] = df[column].map(smooth)
    return df


# Example data
data = {
    'color': ['red', 'blue', 'green', 'red', 'blue', 'green'],
    'target': [1, 0, 0, 1, 1, 0]
}
df = pd.DataFrame(data)

# Apply the function to the dataset
df_encoded = target_encode_smoothing(df, 'color', 'target', k=2)
print(df_encoded)