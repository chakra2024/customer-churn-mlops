"""Tests for src/data.py."""

import pandas as pd
import pytest

from src.data import clean_data, find_next_batch_number, validate_data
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


def test_find_next_batch_number_skips_batches_already_predicted(tmp_path):
    """If batches 1 and 2 already have predictions files, the next batch must be 3."""
    # tmp_path is an empty temporary folder that pytest creates for this test
    (tmp_path / "batch_1_predictions.csv").write_text("done")
    (tmp_path / "batch_2_predictions.csv").write_text("done")

    assert find_next_batch_number(tmp_path) == 3


def test_validate_data_accepts_new_customers_without_churn():
    """New customers have no Churn column yet, so validation with has_target=False must pass."""
    new_customers_df = make_customers().drop(columns=["Churn"])

    # No error means the test passes
    validate_data(new_customers_df, has_target=False)
