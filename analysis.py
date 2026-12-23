"""
Assignment 2: Analyze a Dataset with NumPy and Pandas
Dataset: Netflix Movies and TV Shows (netflix_titles.csv)

Run from the project folder with:  python analysis.py
"""

import numpy as np
import pandas as pd

# Show more columns when printing so the tables are readable in the terminal
pd.set_option("display.max_columns", 20)
pd.set_option("display.width", 140)


def section(title):
    """Print a clear header so each part of the output is easy to find."""
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


# ---------------------------------------------------------------------------
# 1. Load the data and inspect it
# ---------------------------------------------------------------------------
df = pd.read_csv("data/netflix_titles.csv")

section("1. Load and inspect")
print("First 5 rows:")
print(df.head())
print("\nShape (rows, columns):", df.shape)
print("\nData types:")
print(df.dtypes)
print("\nMissing values per column:")
print(df.isna().sum())
