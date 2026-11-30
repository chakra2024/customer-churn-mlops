"""Tests for src/data.py."""

import pandas as pd
import pytest

from src.data import clean_data, validate_data
from tests.sample_data import make_customers


def test_clean_data_fills_blank_total_charges_with_zero():
    """Blank TotalCharges values (new customers) must become 0, and text numbers must become real numbers."""
    raw_df = pd.DataFrame(
        {
            "TotalCharges": ["100.5", " ", "20"],
            "SeniorCitizen": [0, 1, 0],
        }
    )

    clean_df = clean_data(raw_df)

    assert clean_df["TotalCharges"].tolist() == [100.5, 0.0, 20.0]


def test_validate_data_fails_when_column_missing():
    """Validation must stop with an error if a column the model needs (here: tenure) is missing."""
    customers_df = make_customers().drop(columns=["tenure"])

    with pytest.raises(ValueError):
        validate_data(customers_df)


def test_validate_data_fails_on_unexpected_churn_value():
    """Validation must stop with an error if Churn has a value other than "Yes" or "No"."""
    customers_df = make_customers()
    customers_df.loc[0, "Churn"] = "Maybe"

    with pytest.raises(ValueError):
        validate_data(customers_df)
