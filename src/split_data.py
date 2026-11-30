"""Split the raw data into historical data and batches of "new customers".

This is the same split as notebooks/00_data_split.ipynb. Run it once with:
    python -m src.split_data
"""

import math

from sklearn.model_selection import train_test_split

from src import config
from src.data import load_data


def split_historical_and_reserve(raw_df):
    """Split the raw data into 80% historical data and a 20% reserve.

    The split is stratified, so both parts keep the same churn share.
    """
    historical_df, reserve_df = train_test_split(
        raw_df,
        test_size=config.RESERVE_SHARE,
        stratify=raw_df[config.TARGET_COLUMN],
        random_state=config.RANDOM_SEED,
    )
    return historical_df, reserve_df


def split_into_batches(reserve_df):
    """Cut the reserve into equal batches. The last batch can be a little smaller."""
    # Rows per batch, rounded up so no rows are left over
    batch_size = math.ceil(len(reserve_df) / config.NUMBER_OF_BATCHES)

    batches = []
    for batch_number in range(config.NUMBER_OF_BATCHES):
        start = batch_number * batch_size
        end = start + batch_size
        batch_df = reserve_df.iloc[start:end]
        batches.append(batch_df)
    return batches


def main():
    """Load the raw data, split it, check the result and save the files."""
    raw_df = load_data(config.RAW_FILE)
    historical_df, reserve_df = split_historical_and_reserve(raw_df)
    batches = split_into_batches(reserve_df)

    # Every row must end up in exactly one place
    total_batch_rows = 0
    for batch_df in batches:
        total_batch_rows = total_batch_rows + len(batch_df)
    if len(historical_df) + total_batch_rows != len(raw_df):
        raise ValueError("Row counts do not add up")

    # Save the historical data
    config.HISTORICAL_FILE.parent.mkdir(parents=True, exist_ok=True)
    historical_df.to_csv(config.HISTORICAL_FILE, index=False)
    print(f"Saved {config.HISTORICAL_FILE.name}: {len(historical_df)} rows")

    # Save each batch as batch_1.csv, batch_2.csv, ...
    config.BATCHES_DIR.mkdir(parents=True, exist_ok=True)
    for batch_number, batch_df in enumerate(batches, start=1):
        batch_file = config.BATCHES_DIR / f"batch_{batch_number}.csv"
        batch_df.to_csv(batch_file, index=False)
        print(f"Saved {batch_file.name}: {len(batch_df)} rows")


if __name__ == "__main__":
    main()
