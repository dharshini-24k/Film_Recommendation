# FilmRecs — Find what to watch next
# Machine Learning experimentation and recommendation pipeline

import random
import numpy as np
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel, cosine_similarity


# ------------------------------------------------------------
# 1. IMPORTS & DATASET LOADING
# ------------------------------------------------------------

def load_imdb_data(filepath="IMDB_10000.csv", verbose=True):
    """Load the IMDb dataset; optionally print a short preview."""
    df = pd.read_csv(filepath)
    if verbose:
        print("Dataset shape (rows, columns):", df.shape)
        print("Columns:", list(df.columns))
        print("\nFirst 5 rows:")
        print(df.head())
    return df


# ------------------------------------------------------------
# 2. DATA PREPROCESSING & CLEANING
# ------------------------------------------------------------

def preprocess_imdb_data(df, verbose=True):
    """Clean movie data and build a combined text feature for TF-IDF."""
    data = df.copy()

    data["clean_title"] = data["title"].fillna("").astype(str).str.strip()

    data["year_num"] = pd.to_numeric(
        data["year"].astype(str).str.extract(r"(\d{4})")[0],
        errors="coerce"
    )

    data["rating_num"] = pd.to_numeric(data["rating"], errors="coerce")

    data["votes_num"] = pd.to_numeric(
        data["votes"].astype(str).str.replace(",", "", regex=False),
        errors="coerce"
    )

    data["runtime_min"] = pd.to_numeric(
        data.get("runtime", pd.Series("", index=data.index))
        .astype(str).str.extract(r"(\d+)")[0],
        errors="coerce"
    )
    data["cert_clean"] = (
        data.get("certificate", pd.Series("", index=data.index))
        .fillna("").astype(str).str.strip()
    )
    data["genre_clean"] = (
        data["genre"].fillna("Unknown").astype(str).str.strip()
    )
    data["desc_clean"] = (
        data.get("desc", pd.Series("", index=data.index))
        .fillna("").astype(str).str.strip()
    )

    data["genres_list"] = data["genre_clean"].apply(
        lambda g: [
            item.strip()
            for item in g.split(",")
            if item.strip() and item.strip().lower() != "unknown"
        ]
    )

    # Give genre terms slightly more weight alongside plot-description terms.
    genres_repeated = data["genres_list"].apply(
        lambda lst: " ".join(lst * 2)
    )
    data["content_text"] = (
        genres_repeated + " " + data["desc_clean"]
    ).str.strip()

    # IMDb-style weighted rating.
    valid_ratings = data["rating_num"].dropna()
    C = float(valid_ratings.mean()) if not valid_ratings.empty else 6.5
    m = 500.0

    v = data["votes_num"].fillna(0.0)
    R = data["rating_num"].fillna(C)

    data["weighted_score"] = (
        ((v / (v + m)) * R) + ((m / (v + m)) * C)
    ).round(3)

    data = data.drop_duplicates(
        subset=["clean_title"]
    ).reset_index(drop=True)

    if verbose:
        print("Cleaned dataset shape:", data.shape)
        print(
            "Missing values after cleaning:\n",
            data[
                [
                    "clean_title",
                    "genre_clean",
                    "desc_clean",
                    "rating_num",
                    "votes_num"
                ]
            ].isnull().sum()
        )

    return data


# ------------------------------------------------------------
# 3. EXPLORATORY DATA ANALYSIS (EDA)
# ------------------------------------------------------------

def explore_imdb_data(data):
    """Print dataset summary statistics and plot key distributions."""
    print("=== BASIC DATASET STATISTICS ===")
    print(f"Total unique titles: {len(data)}")
    print(f"Titles with ratings: {data['rating_num'].notna().sum()}")
    print(
        f"Rating range: {data['rating_num'].min()} "
        f"to {data['rating_num'].max()}"
    )
    print(f"Average rating: {data['rating_num'].mean():.2f}")
    print(f"Median votes: {data['votes_num'].median():.0f}")

    import matplotlib.pyplot as plt

    plt.figure(figsize=(11, 7))

    # Rating distribution.
    plt.subplot(2, 2, 1)
    data["rating_num"].dropna().hist(
        bins=20,
        edgecolor="black"
    )
    plt.title("Rating Distribution")
    plt.xlabel("Rating")
    plt.ylabel("Count")

    # Vote distribution on a log scale.
    plt.subplot(2, 2, 2)
    pos_votes = data["votes_num"].dropna()
    pos_votes = pos_votes[pos_votes > 0]
    plt.hist(
        np.log10(pos_votes),
        bins=30,
        edgecolor="black"
    )
    plt.title("Log10(Votes) Distribution")
    plt.xlabel("log10(Number of Votes)")
    plt.ylabel("Count")

    # Most common genres.
    plt.subplot(2, 2, 3)
    all_genres = [
        genre
        for genre_list in data["genres_list"]
        for genre in genre_list
    ]
    pd.Series(all_genres).value_counts().head(10).plot(
        kind="bar",
        rot=45
    )
    plt.title("Top 10 Genres")
    plt.xlabel("Genre")
    plt.ylabel("Titles")

    # Highest weighted scores.
    plt.subplot(2, 2, 4)
    top_scored = data.sort_values(
        "weighted_score",
        ascending=False
    ).head(8)

    plt.barh(
        top_scored["clean_title"][::-1],
        top_scored["weighted_score"][::-1]
    )
    plt.title("Top Titles by Weighted Score")
    plt.xlabel("Weighted Score")

    plt.tight_layout()
    plt.show()


# ------------------------------------------------------------
# 4. CONTENT-BASED RECOMMENDER
#    TF-IDF + COSINE SIMILARITY
# ------------------------------------------------------------

class ContentBasedRecommender:
    def __init__(self, max_features=5000, ngram_range=(1, 2)):
        self.vectorizer = TfidfVectorizer(
            stop_words="english",
            max_features=max_features,
            ngram_range=ngram_range
        )
        self.tfidf_matrix = None
        self.movies_df = None

    def fit(self, movies_df):
        """Fit TF-IDF on the processed movie-content text."""
        self.movies_df = movies_df.copy().reset_index(drop=True)

        self.tfidf_matrix = self.vectorizer.fit_transform(
            self.movies_df["content_text"]
        )

        print(f"TF-IDF matrix fitted: {self.tfidf_matrix.shape}")

    def find_movie_index(self, movie_title):
        """Find a movie by exact title first, then partial title."""
        query = (movie_title or "").strip().lower()

        if not query:
            return None

        exact = self.movies_df.index[
            self.movies_df["clean_title"].str.lower() == query
        ].tolist()

        if exact:
            return exact[0]

        partial = self.movies_df.index[
            self.movies_df["clean_title"].str.lower().str.contains(
                query,
                regex=False,
                na=False
            )
        ].tolist()

        return partial[0] if partial else None

    def recommend(
        self,
        movie_title,
        genre_filter=None,
        n_recommendations=10
    ):
        """Recommend similar movies using content similarity and rating quality."""
        idx = self.find_movie_index(movie_title)

        if idx is None:
            return None

        # Compare the selected movie with every movie in the dataset.
        sim_scores = linear_kernel(
            self.tfidf_matrix[idx:idx + 1],
            self.tfidf_matrix
        ).flatten()

        candidates = self.movies_df[
            self.movies_df.index != idx
        ].copy()

        candidates["similarity"] = sim_scores[candidates.index]

        # Apply an optional genre filter.
        if genre_filter and genre_filter != "Any Genre":
            filtered = candidates[
                candidates["genres_list"].apply(
                    lambda gl: genre_filter in gl
                )
            ]

            if not filtered.empty:
                candidates = filtered

        # Normalize weighted ratings to a 0–1 range.
        max_ws = max(
            1e-9,
            float(candidates["weighted_score"].max())
        )
        min_ws = float(candidates["weighted_score"].min())
        span = max(1e-9, max_ws - min_ws)

        candidates["quality_norm"] = (
            candidates["weighted_score"] - min_ws
        ) / span

        # Blend 75% content similarity and 25% rating quality.
        candidates["final_score"] = (
            0.75 * candidates["similarity"]
            + 0.25 * candidates["quality_norm"]
        )

        ranked = candidates.sort_values(
            "final_score",
            ascending=False
        ).head(n_recommendations)

        return ranked[
            [
                "clean_title",
                "year_num",
                "genre_clean",
                "rating_num",
                "votes_num",
                "similarity",
                "final_score"
            ]
        ].copy()


# ------------------------------------------------------------
# 5. MOVIE RECOMMENDATION SYSTEM
# ------------------------------------------------------------

class MovieRecommendationSystem:
    MOOD_GENRES = {
        "😌 Feel-Good & Warm": [
            "Comedy", "Drama", "Family", "Romance"
        ],
        "⚡ Thrilling & Action-Packed": [
            "Action", "Thriller", "Crime", "Adventure"
        ],
        "🧠 Mystery & Mind-Bending": [
            "Mystery", "Sci-Fi", "Thriller"
        ],
        "🎭 Deep & Emotional": [
            "Drama", "Biography", "History", "War"
        ],
        "😂 Light & Entertaining": [
            "Comedy", "Animation", "Musical"
        ],
    }

    def __init__(self, filepath="IMDB_10000.csv"):
        self.filepath = filepath
        self.raw_df = None
        self.movies_df = None
        self.cb = ContentBasedRecommender()
        self.all_genres = []

    def setup(self):
        """Load, clean, and fit the recommendation pipeline."""
        self.raw_df = load_imdb_data(self.filepath, verbose=False)
        self.movies_df = preprocess_imdb_data(self.raw_df, verbose=False)

        self.cb.fit(self.movies_df)

        unique_genres = sorted({
            genre
            for genre_list in self.movies_df["genres_list"]
            for genre in genre_list
            if genre
        })

        self.all_genres = ["Any Genre"] + unique_genres

        print("MovieRecommendationSystem ready!")

    def get_mood_queue(
        self,
        mood,
        time_pref="Any Time",
        era_pref="Any Era",
        style_pref="Crowd Favorites",
        count=15
    ):
        """Recommend movies matching a mood and the selected app filters."""
        target_genres = set(self.MOOD_GENRES.get(mood, ["Drama"]))
        df = self.movies_df.copy()

        df["mood_score"] = df["genres_list"].apply(
            lambda genres: len(target_genres.intersection(genres))
            / max(1, len(target_genres))
        )
        df = df[df["mood_score"] > 0]

        if time_pref == "Quick (< 2 hrs)":
            filtered = df[df["runtime_min"].notna() & (df["runtime_min"] < 120)]
            if not filtered.empty:
                df = filtered
        elif time_pref == "Medium (2–2.5 hrs)":
            filtered = df[
                df["runtime_min"].notna()
                & (df["runtime_min"] >= 120)
                & (df["runtime_min"] <= 150)
            ]
            if not filtered.empty:
                df = filtered
        elif time_pref == "Long (2.5+ hrs)":
            filtered = df[df["runtime_min"].notna() & (df["runtime_min"] > 150)]
            if not filtered.empty:
                df = filtered

        if era_pref == "Recent (2018+)":
            filtered = df[df["year_num"].notna() & (df["year_num"] >= 2018)]
            if not filtered.empty:
                df = filtered
        elif era_pref == "2000s – 2017":
            filtered = df[
                df["year_num"].notna()
                & df["year_num"].between(2000, 2017)
            ]
            if not filtered.empty:
                df = filtered
        elif era_pref == "Classics (Before 2000)":
            filtered = df[df["year_num"].notna() & (df["year_num"] < 2000)]
            if not filtered.empty:
                df = filtered

        if style_pref == "Hidden Gems":
            filtered = df[
                (df["rating_num"] >= 7.2)
                & (df["votes_num"] >= 100)
                & (df["votes_num"] <= 5000)
            ]
            if not filtered.empty:
                df = filtered
            sort_columns = ["mood_score", "rating_num"]
        else:
            sort_columns = ["mood_score", "weighted_score"]

        pool = df.sort_values(
            sort_columns,
            ascending=[False, False]
        ).head(40)

        if pool.empty:
            return []

        shuffled = pool.sample(
            n=min(count, len(pool)),
            random_state=random.randint(1, 999999)
        )
        return [row for _, row in shuffled.iterrows()]

    def get_similar_queue(
        self,
        movie_title,
        genre_filter="Any Genre",
        count=15
    ):
        """Return a queue of movies similar to the selected movie."""
        recs = self.cb.recommend(
            movie_title=movie_title,
            genre_filter=genre_filter,
            n_recommendations=count
        )

        if recs is None or recs.empty:
            return []

        matched_rows = (
            self.movies_df
            .set_index("clean_title")
            .loc[recs["clean_title"]]
            .reset_index()
        )

        return [
            row
            for _, row in matched_rows.iterrows()
        ]

    def get_surprise_movie(self):
        """Return one random movie, preferring movies with ratings."""
        rated_pool = self.movies_df[
            self.movies_df["rating_num"].notna()
        ]

        pool = (
            rated_pool
            if not rated_pool.empty
            else self.movies_df
        )

        return pool.sample(
            n=1,
            random_state=random.randint(1, 999999)
        ).iloc[0]


# ------------------------------------------------------------
# 6. EVALUATION
# ------------------------------------------------------------

def evaluate_recommender(movies_df):
    """Calculate genre-overlap Precision@10 and Recall@10 for test movies."""

    vectorizer = TfidfVectorizer(
        stop_words="english",
        max_features=5000,
        ngram_range=(1, 2)
    )

    tfidf_matrix = vectorizer.fit_transform(
        movies_df["content_text"]
    )

    test_movies = [
        "Drishyam",
        "Kantara",
        "Jai Bhim",
        "Ratsasan",
        "3 Idiots"
    ]

    results = []

    for title in test_movies:
        matches = movies_df.index[
            movies_df["clean_title"].str.lower() == title.lower()
        ].tolist()

        if not matches:
            print(f"{title} not found")
            continue

        idx = matches[0]

        similarities = cosine_similarity(
            tfidf_matrix[idx],
            tfidf_matrix
        ).flatten()

        candidates = movies_df.copy()
        candidates["similarity"] = similarities
        candidates = candidates[
            candidates.index != idx
        ]

        top_10 = candidates.nlargest(
            10,
            "similarity"
        )

        original_genres = set(
            movies_df.iloc[idx]["genres_list"]
        )

        relevant_count = sum(
            bool(original_genres.intersection(set(genres)))
            for genres in top_10["genres_list"]
        )

        relevant_total = sum(
            bool(original_genres.intersection(set(genres)))
            for genres in candidates["genres_list"]
        )

        precision = (
            relevant_count / len(top_10)
            if len(top_10) else 0
        )

        recall = (
            relevant_count / relevant_total
            if relevant_total else 0
        )

        results.append({
            "Movie": title,
            "Precision@10": round(precision, 3),
            "Recall@10": round(recall, 3)
        })

    evaluation_df = pd.DataFrame(results)

    print("\nEvaluation Results:")
    if evaluation_df.empty:
        print("No test movies were found in the dataset.")
    else:
        print(evaluation_df.to_string(index=False))
        print(
            "\nAverage Precision@10:",
            round(evaluation_df["Precision@10"].mean(), 3)
        )
        print(
            "Average Recall@10:",
            round(evaluation_df["Recall@10"].mean(), 3)
        )

    return evaluation_df


# ------------------------------------------------------------
# 7. RUN THE PROJECT
# ------------------------------------------------------------

if __name__ == "__main__":
    raw_df = load_imdb_data("IMDB_10000.csv")

    movies_df = preprocess_imdb_data(raw_df)

    explore_imdb_data(movies_df)

    cb_recommender = ContentBasedRecommender()
    cb_recommender.fit(movies_df)

    print("\nExample recommendations for Drishyam:")
    example_recommendations = cb_recommender.recommend(
        "Drishyam",
        n_recommendations=5
    )
    print(example_recommendations)

    rec_system = MovieRecommendationSystem("IMDB_10000.csv")
    rec_system.setup()

    evaluation_df = evaluate_recommender(movies_df)
