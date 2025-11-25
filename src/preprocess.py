import pandas as pd 
import numpy as np

def load_data (path):
    return pd.read_csv(path)

def encode_and_replace(df, col, threshold=500):
    # Before grouping
    print(f"\n[Before Encoding] {col}")
    print(df[col].value_counts())

    # Replace rare categories with "Other", keep "Unknown"
    counts = df[col].value_counts()
    rare = counts[(counts < threshold) & (counts.index != 'Unknown')].index
    df[col] = df[col].replace(rare, 'Other')

    # Print after grouping, before dummies
    print(f"\n[After Grouping, Before One-Hot] {col}")
    print(df[col].value_counts())

    # One-hot encode
    dummies = pd.get_dummies(df[col], prefix=col, drop_first=True)
    df = pd.concat([df.drop(col, axis=1), dummies], axis=1)

    # Print dummy column counts
    #print(f"\n[After One-Hot Encoding] {col}")
    #for dummy_col in dummies.columns:
    #    print(f"{dummy_col}: {dummies[dummy_col].sum()}")

    return df

def missing_values_summary(df, missing_symbol="?"):
    """
    Returns a DataFrame summarizing the number and percentage of missing values in each column.

    Parameters:
        df (pd.DataFrame): The DataFrame to analyze.
        missing_symbol (str): The symbol or value representing missing entries (default is "?").

    Returns:
        pd.DataFrame: A summary with columns ['Missing Values', 'Percentage (%)'].
    """
    missing_counts = (df == missing_symbol).sum()
    total_rows = len(df)
    missing_percent = (missing_counts / total_rows) * 100

    missing_summary = pd.DataFrame({
        "Missing Values": missing_counts,
        "Percentage (%)": missing_percent.round(2)
    })

    return missing_summary

def analyze_and_drop_duplicates(df):
    """
    Analyzes and removes duplicate rows from a DataFrame.

    Parameters:
        df (pd.DataFrame): The DataFrame to analyze and clean.

    Returns:
        pd.DataFrame: A cleaned DataFrame with duplicates removed.
    """
    print("=== DUPLICATES ANALYSIS ===")
    duplicate_count = df.duplicated().sum()
    total_rows = len(df)
    unique_rows = total_rows - duplicate_count
    duplicate_percent = (duplicate_count / total_rows) * 100

    print(f"Duplicate rows: {duplicate_count}")
    print(f"Unique rows: {unique_rows}")
    print(f"Percentage of duplicates: {duplicate_percent:.2f}%")

    # Drop duplicates
    df = df.drop_duplicates()

    # Print message after dropping
    if duplicate_count > 0:
        print(f"\n✅ {duplicate_count} duplicate rows were removed. New total rows: {len(df)}")
    else:
        print("\n✅ No duplicate rows found — nothing removed.")

    return df




def manual_train_test_split(df, target_col="income", test_ratio=0.2, random_state=None):
    """
    Splits a DataFrame into training and testing sets manually (without sklearn).

    Parameters:
        df (pd.DataFrame): The full dataset.
        target_col (str): The name of the target column.
        test_ratio (float): The fraction of the dataset to use for testing (default 0.2).
        random_state (int, optional): Random seed for reproducibility.

    Returns:
        X_train, X_test, y_train, y_test (np.ndarray)
    """
    if random_state is not None:
        np.random.seed(random_state)

    # Separate features and target
    X = df.drop(target_col, axis=1).values.astype(float)
    y = df[target_col].values

    # Compute split sizes
    n = len(df)
    test_size = int(test_ratio * n)

    # Shuffle indices
    indices = np.arange(n)
    np.random.shuffle(indices)

    # Split indices
    test_idx = indices[:test_size]
    train_idx = indices[test_size:]

    # Split data
    X_train, X_test = X[train_idx], X[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]

    # Print summary
    print("=== DATA SPLIT SUMMARY ===")
    print(f"Total samples: {n}")
    print(f"Train samples: {len(train_idx)} ({(1 - test_ratio) * 100:.1f}%)")
    print(f"Test samples:  {len(test_idx)} ({test_ratio * 100:.1f}%)")
    print(f"X_train: {X_train.shape}, y_train: {y_train.shape}")
    print(f"X_test:  {X_test.shape}, y_test:  {y_test.shape}")

    return X_train, X_test, y_train, y_test

def standardize_columns(df, columns):
    """
    Standardizes selected numeric columns in a DataFrame using z-score normalization.

    Formula: (x - mean) / std

    Parameters:
        df (pd.DataFrame): The input DataFrame.
        columns (list): List of column names to standardize.

    Returns:
        pd.DataFrame: DataFrame with standardized columns (modifies a copy).
    """
    df = df.copy()  # avoid changing the original DataFrame
    for col in columns:
        mean = df[col].mean()
        std = df[col].std()
        if std != 0:  # avoid division by zero
            df[col] = (df[col] - mean) / std
        else:
            print(f"⚠️ Column '{col}' has zero standard deviation; skipping normalization.")
    return df



    