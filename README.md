# FilmRecs — Find What to Watch Next
**[Live Demo](https://film-recommendationn.streamlit.app/) 

FilmRecs is a content-based movie recommendation system built using Python and Machine Learning. It helps users discover movies based on their interests, moods and preferences through an interactive Streamlit application.

The project uses the IMDb 10,000 movie dataset and combines TF-IDF vectorization, cosine similarity and weighted ratings to generate recommendations.

## Features

- **Mood Quiz:** Discover movies based on mood, available time, release era and viewing preferences.
- **Because You Like:** Find movies similar to a title you already enjoy using content-based filtering.
- **Surprise Me:** Get a random recommendation from the movie catalogue.
- **Watchlist:** Save interesting recommendations during your session.
- **One Recommendation at a Time:** Explore suggestions through a simple, focused interface.
- **Theme-Friendly Design:** A clean interface compatible with light and dark themes.

## Machine Learning Approach

FilmRecs uses content-based filtering to identify movies with similar characteristics.

- **Data Preprocessing:** Cleans and prepares movie information, including genres, ratings, vote counts and plot descriptions.
- **TF-IDF Vectorization:** Converts movie content into numerical feature representations.
- **Cosine Similarity:** Measures similarity between movies based on their content.
- **Recommendation Ranking:** Combines similarity scores with weighted IMDb ratings to rank recommendations.
- **Mood-Based Discovery:** Uses genre matching and preference-based filtering to suggest movies for different moods.

## Tech Stack

- Python
- Pandas and NumPy
- Scikit-learn
- Matplotlib
- Streamlit
- Jupyter Notebook

## Project Structure

```text
FilmRecs/
├── app.py
├── Movie_Rec_Sys.py
├── IMDB_10000.csv
├── requirements.txt
├── README.md
└── .gitignore
```

## Getting Started

Clone the repository:

```bash
git clone https://github.com/dharshini-24k/Film_Recommendation.git
```

Navigate to the project directory:

```bash
cd Film_Recommendation
```

Install the dependencies:

```bash
pip install -r requirements.txt
```

Run the application:

```bash
streamlit run app.py
```

## Dataset

The project uses the IMDb 10,000 movie dataset, containing movie titles, release years, genres, plot descriptions, ratings, vote counts, runtime and certification details.

## Project Objective

FilmRecs explores the application of Machine Learning in recommendation systems, focusing on content-based filtering, text vectorization and similarity measurement.

The project was developed as a practical exploration of building and deploying an end-to-end Machine Learning application.
