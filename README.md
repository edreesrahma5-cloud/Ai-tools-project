# Netflix Movies and TV Shows: Analysis with NumPy and Pandas

Assignment 2 for the AI Tools course. The project loads a real dataset, cleans it with
Pandas, runs numerical calculations with NumPy, and tracks every step in Git.

## Dataset

- **Name:** Netflix Movies and TV Shows (`netflix_titles.csv`)
- **Source:** https://github.com/NTP09/Netflix-Movies-and-TV-Shows-Dataset
  (direct file: https://raw.githubusercontent.com/NTP09/Netflix-Movies-and-TV-Shows-Dataset/main/netflix_titles.csv)
- **Size:** 8,807 rows and 12 columns (about 3.4 MB), stored in `data/netflix_titles.csv`
- **Columns:** show_id, type, title, director, cast, country, date_added, release_year,
  rating, duration, listed_in, description
- **Missing values:** director (2,634), country (831), cast (825), date_added (10),
  rating (4), duration (3)

## Project structure

```
Ai-tools-project/
├── data/
│   └── netflix_titles.csv
├── analysis.py
├── README.md
└── .gitignore
```

## How to run

You need Python 3 with Pandas and NumPy.

```bash
pip install pandas numpy
python analysis.py
```

Run the command from the project folder, because the script reads `data/netflix_titles.csv`
with a relative path. All results are printed in the terminal, in numbered sections.

## What the script does

**Pandas**
1. Loads the CSV and shows `head()`, `shape`, `dtypes` and `isna().sum()`.
2. Cleans missing values: `fillna("Unknown")` for director, cast, country and rating, and
   `dropna` for the 10 rows with no `date_added`. Each choice is explained in a comment.
   It also fixes 3 rows where the duration was stored in the rating column.
3. Selects rows and columns with `loc` (by label) and `iloc` (by position).
4. Filters movies released in 2020 or later (a condition on `type` and `release_year`).
5. Creates new columns: `duration_min`, `seasons`, `year_added` and `years_to_netflix`.
6. Sorts with `sort_values` to show the 5 longest movies and the 5 TV shows with the most seasons.
7. Groups with `groupby`: titles added per year, movie length by rating
   (count, mean, median, max), and years from release to Netflix by type.

**NumPy** (done on the `numpy-analysis` branch, then merged into `main`)
1. Converts movie duration to an array with `.to_numpy()` and calculates the mean,
   standard deviation, maximum and `argmax`.
2. Labels movies over 150 minutes as "Long" with `np.where` and selects them with a boolean mask.
3. Normalizes duration with broadcasting: `(x - x.mean()) / x.std()`.
4. Compares the Pandas and NumPy standard deviation (Pandas uses ddof=1, NumPy uses ddof=0).

## Findings

The catalog is mostly movies: 6,131 of the 8,807 titles (about 70%) are movies and 2,676
are TV shows. Netflix added titles slowly until 2015, then very fast, with the peak in
2019 (2,016 titles added) and a small drop in 2020 and 2021. The average movie is about
99.6 minutes long with a standard deviation of 28.3 minutes; only 245 movies (4%) run
longer than 150 minutes, and the longest is *Black Mirror: Bandersnatch* at 312 minutes.
Movies for young children are much shorter (TV-Y movies average 48 minutes, TV-14 movies
average 110 minutes), and TV shows usually arrive on Netflix in the same year they are
released (median 0 years) while movies arrive about 2 years later (median), which
suggests many of the TV shows are Netflix's own productions.

**Limitation:** the data is a snapshot that ends in September 2021, so 2021 is only a
partial year and the drop after 2019 may partly be caused by that. Movies and TV shows also
use different duration units (minutes and seasons), so their lengths cannot be compared
directly, and 14 titles have an added date earlier than their release year, which points
to some errors in the source data.
