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
# ---------------------------------------------------------------------------
# 2. Clean the data
# ---------------------------------------------------------------------------
section("2. Clean missing values")

# Data problem found while inspecting: 3 Louis C.K. specials have their
# duration ("74 min") stored in the rating column and an empty duration.
# We move the value to the right column before handling missing values.
shifted = df["rating"].str.contains("min", na=False)
print("Rows with the duration stored in 'rating':", shifted.sum())
df.loc[shifted, "duration"] = df.loc[shifted, "rating"]
df.loc[shifted, "rating"] = np.nan

# director: about 30% missing. Dropping these rows would throw away a third
# of the data, so we use fillna with "Unknown" (it is a text column and we
# do no maths on it).
df["director"] = df["director"].fillna("Unknown")

# cast: about 9% missing. Same reason as director: keep the rows, fillna.
df["cast"] = df["cast"].fillna("Unknown")

# country: about 9% missing. Filling with the most common country (United
# States) would make the US count look bigger than it is, so we fillna with
# "Unknown" instead.
df["country"] = df["country"].fillna("Unknown")

# rating: only a few rows are missing. We cannot guess an age rating, but
# the rows are still useful, so fillna with "Unknown".
df["rating"] = df["rating"].fillna("Unknown")

# date_added: only 10 rows are missing. We need a real date to work out the
# year added, and we cannot invent one, so dropna on this column.
df = df.dropna(subset=["date_added"])

# duration: after the fix above nothing should be missing; dropna is a
# safety net in case any row is still empty.
df = df.dropna(subset=["duration"])

# Convert date_added from text ("September 25, 2021") to a real date.
# Some values have a leading space, so we strip it first.
df["date_added"] = pd.to_datetime(df["date_added"].str.strip(), format="%B %d, %Y")

print("\nMissing values after cleaning:")
print(df.isna().sum())
print("Shape after cleaning:", df.shape)
# ---------------------------------------------------------------------------
# 3. Select rows and columns with loc and iloc
# ---------------------------------------------------------------------------
section("3. Selecting with loc and iloc")

# loc selects by label: rows 0 to 4 (by index label) and named columns
print("loc -> rows with labels 0-4, columns title/type/release_year:")
print(df.loc[0:4, ["title", "type", "release_year"]])

# iloc selects by position: rows at positions 10-14 and the first 3 columns
print("\niloc -> rows at positions 10-14, first 3 columns:")
print(df.iloc[10:15, 0:3])

# ---------------------------------------------------------------------------
# 4. Filter rows with a condition on two columns
# ---------------------------------------------------------------------------
section("4. Filter: movies released in 2020 or later")

recent_movies = df[(df["type"] == "Movie") & (df["release_year"] >= 2020)]
print("Number of movies released in 2020 or later:", len(recent_movies))
print(recent_movies[["title", "type", "release_year", "country"]].head())
