import pytest
import pandas as pd
from sklearn.preprocessing import MinMaxScaler, StandardScaler, RobustScaler

from src.task3_data_scaling import apply_min_max_scaling, apply_standard_scaling, apply_robust_scaling


def test_min_max_scaling():
    data = {
        'feature1': [1, 2, 3, 4, 5],
        'feature2': [10, 20, 30, 40, 50],
        'feature3': [100, 200, 300, 400, 500]
    }
    df = pd.DataFrame(data)

    df_min_max_scaled = apply_min_max_scaling(df, ['feature1', 'feature2', 'feature3'])

    pd.testing.assert_frame_equal(df_min_max_scaled[df.columns], df)
    assert df_min_max_scaled['feature1_min_max'].min() == 0, "Min-Max scaling failed to set minimum to 0 for 'feature1'."
    assert df_min_max_scaled['feature1_min_max'].max() == 1, "Min-Max scaling failed to set maximum to 1 for 'feature1'."
    assert df_min_max_scaled['feature2_min_max'].min() == 0, "Min-Max scaling failed to set minimum to 0 for 'feature2'."
    assert df_min_max_scaled['feature2_min_max'].max() == 1, "Min-Max scaling failed to set maximum to 1 for 'feature2'."
    assert df_min_max_scaled['feature3_min_max'].min() == 0, "Min-Max scaling failed to set minimum to 0 for 'feature3'."
    assert df_min_max_scaled['feature3_min_max'].max() == 1, "Min-Max scaling failed to set maximum to 1 for 'feature3'."


def test_standard_scaling():
    data = {
        'feature1': [1, 2, 3, 4, 5],
        'feature2': [10, 20, 30, 40, 50],
        'feature3': [100, 200, 300, 400, 500]
    }
    df = pd.DataFrame(data)

    df_standard_scaled = apply_standard_scaling(df, ['feature1', 'feature2', 'feature3'])

    pd.testing.assert_frame_equal(df_standard_scaled[df.columns], df)
    assert pytest.approx(df_standard_scaled['feature1_standard'].mean(),
                         abs=1e-9) == 0, "Standard scaling failed to set mean to 0 for 'feature1'."
    assert pytest.approx(df_standard_scaled['feature1_standard'].std(),
                         rel=0.15) == 1, "Standard scaling failed to set standard deviation to 1 for 'feature1'."
    assert pytest.approx(df_standard_scaled['feature2_standard'].mean(),
                         abs=1e-9) == 0, "Standard scaling failed to set mean to 0 for 'feature2'."
    assert pytest.approx(df_standard_scaled['feature2_standard'].std(),
                         rel=0.15) == 1, "Standard scaling failed to set standard deviation to 1 for 'feature2'."
    assert pytest.approx(df_standard_scaled['feature3_standard'].mean(),
                         abs=1e-9) == 0, "Standard scaling failed to set mean to 0 for 'feature3'."
    assert pytest.approx(df_standard_scaled['feature3_standard'].std(),
                         rel=0.15) == 1, "Standard scaling failed to set standard deviation to 1 for 'feature3'."


def test_robust_scaling():
    data = {
        'feature1': [1, 2, 3, 4, 5],
        'feature2': [10, 20, 30, 40, 50],
        'feature3': [100, 200, 300, 400, 500]
    }
    df = pd.DataFrame(data)

    df_robust_scaled = apply_robust_scaling(df, ['feature1', 'feature2', 'feature3'])

    pd.testing.assert_frame_equal(df_robust_scaled[df.columns], df)
    assert df_robust_scaled['feature1_robust'].median() == 0, "Robust scaling failed to set median to 0 for 'feature1'."
    assert df_robust_scaled['feature2_robust'].median() == 0, "Robust scaling failed to set median to 0 for 'feature2'."
    assert df_robust_scaled['feature3_robust'].median() == 0, "Robust scaling failed to set median to 0 for 'feature3'."
