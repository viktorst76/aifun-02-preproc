import pandas as pd


def calculate_bmi(df):
    df['BMI'] = df['weight'] / (df['height'] ** 2)
    return df


def categorize_bmi(df):
    bins = [0, 18.5, 25, 30, float('inf')]
    labels = ['Underweight', 'Normal weight', 'Overweight', 'Obese']
    df['BMI_category'] = pd.cut(df['BMI'], bins=bins, labels=labels, right=False).astype(str)
    return df


# Example data
data = {
    'height': [1.60, 1.75, 1.82, 1.90, 1.65],
    'weight': [55, 80, 72, 90, 70]
}
df = pd.DataFrame(data)

# Apply the functions to the dataset
df = calculate_bmi(df)
df = categorize_bmi(df)
print(df)