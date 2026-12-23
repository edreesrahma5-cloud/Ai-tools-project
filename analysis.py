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
# ---------------------------------------------------------------------------
# 5. New columns calculated from existing columns
# ---------------------------------------------------------------------------
section("5. New columns")

# duration looks like "90 min" or "2 Seasons". Split it into the number and
# the unit so we can do maths on the number.
parts = df["duration"].str.split(" ", n=1, expand=True)
df["duration_value"] = parts[0].astype(int)
df["duration_unit"] = parts[1]

# Movies are measured in minutes, TV shows in seasons, so we keep them in
# two separate numeric columns (the other one is left empty on purpose).
df["duration_min"] = df["duration_value"].where(df["type"] == "Movie")
df["seasons"] = df["duration_value"].where(df["type"] == "TV Show")

# Year the title was added to Netflix, and how many years it took after its
# release to arrive on Netflix.
df["year_added"] = df["date_added"].dt.year
df["years_to_netflix"] = df["year_added"] - df["release_year"]

print(df[["title", "duration", "duration_min", "seasons",
          "release_year", "year_added", "years_to_netflix"]].head())

# ---------------------------------------------------------------------------
# 6. Sort the data
# ---------------------------------------------------------------------------
section("6. Top 5 longest movies (sort_values)")

longest = df[df["type"] == "Movie"].sort_values("duration_min", ascending=False)
print(longest[["title", "duration_min", "release_year", "country"]].head(5))

section("6b. Top 5 TV shows with the most seasons")
most_seasons = df[df["type"] == "TV Show"].sort_values("seasons", ascending=False)
print(most_seasons[["title", "seasons", "release_year"]].head(5))

# ---------------------------------------------------------------------------
# 7. Group the data
# ---------------------------------------------------------------------------
section("7. groupby")

# Titles added per year, split by type
added_per_year = df.groupby(["year_added", "type"]).size().unstack(fill_value=0)
print("Titles added to Netflix per year:")
print(added_per_year)

# Movie length statistics by rating (count, mean, median, max)
movies = df[df["type"] == "Movie"]
by_rating = (movies.groupby("rating")["duration_min"]
             .agg(["count", "mean", "median", "max"])
             .round(1)
             .sort_values("count", ascending=False))
print("\nMovie length (minutes) by rating:")
print(by_rating)

# How long titles take to reach Netflix, by type
print("\nYears from release to Netflix, by type:")
print(df.groupby("type")["years_to_netflix"].agg(["count", "mean", "median"]).round(2))
# ---------------------------------------------------------------------------
# NumPy work: movie durations as a NumPy array
# ---------------------------------------------------------------------------
section("8. NumPy statistics on movie duration")

movie_titles = movies["title"].to_numpy()
minutes = movies["duration_min"].to_numpy()

mean_min = minutes.mean()
std_min = minutes.std()
max_min = minutes.max()
max_pos = minutes.argmax()   # position of the longest movie in the array

print(f"Number of movies:   {minutes.size}")
print(f"Mean duration:      {mean_min:.2f} minutes")
print(f"Standard deviation: {std_min:.2f} minutes")
print(f"Maximum duration:   {max_min:.0f} minutes")
print(f"argmax position:    {max_pos} -> '{movie_titles[max_pos]}'")

# Pandas std vs NumPy std:
# Pandas .std() divides by (n - 1) by default (sample standard deviation,
# ddof=1), while NumPy .std() divides by n (population standard deviation,
# ddof=0). With about 6,000 movies the two numbers are almost the same; the
# gap would only matter for a very small dataset.
print(f"\nPandas std (ddof=1): {movies['duration_min'].std():.4f}")
print(f"NumPy  std (ddof=0): {minutes.std():.4f}")
print(f"NumPy  std (ddof=1): {minutes.std(ddof=1):.4f}  <- matches Pandas")
# ---------------------------------------------------------------------------
# Threshold with np.where and a boolean mask
# ---------------------------------------------------------------------------
section("9. Long movies (np.where and boolean mask)")

# Threshold: a movie longer than 150 minutes (two and a half hours) is "Long"
THRESHOLD = 150
labels = np.where(minutes > THRESHOLD, "Long", "Normal")
values, counts = np.unique(labels, return_counts=True)
for value, count in zip(values, counts):
    print(f"{value}: {count} movies")

long_mask = minutes > THRESHOLD
print(f"Movies over {THRESHOLD} minutes: {long_mask.sum()} "
      f"({long_mask.mean() * 100:.1f}% of all movies)")
print("Some of them:", movie_titles[long_mask][:5])

# ---------------------------------------------------------------------------
# Normalize with broadcasting (z-score)
# ---------------------------------------------------------------------------
section("10. Normalization (z-scores with broadcasting)")

# mean() and std() are single numbers; NumPy "broadcasts" them across the
# whole array, so every element gets the same subtraction and division.
z_scores = (minutes - minutes.mean()) / minutes.std()

print("First 5 durations:", minutes[:5])
print("First 5 z-scores: ", np.round(z_scores[:5], 2))
print(f"Mean of z-scores: {z_scores.mean():.4f} (should be about 0)")
print(f"Std of z-scores:  {z_scores.std():.4f} (should be 1)")

# Keep the z-score in the DataFrame so it can be used later
movies = movies.assign(duration_z=z_scores)
print("\nMovies more than 3 standard deviations above the mean:")
print(movies.loc[movies["duration_z"] > 3, ["title", "duration_min", "duration_z"]]
      .sort_values("duration_z", ascending=False).head().round(2))
