# FilmRecs — Find what to watch next.

A clean, theme-friendly movie recommendation web app built with Python, `scikit-learn`, and Streamlit (with an exploratory Jupyter Notebook pipeline) on the `IMDB_10000` dataset.

## Features
- **One-Pick-at-a-Time Experience:** Shows a single tailored recommendation at a time with an **Already Seen / Next** button to cycle through matches without overwhelming the screen.
- **Mood Quiz:** Pick a movie based on mood, time available, release era, and pick style (crowd favorites vs. hidden gems).
- **Because You Like...:** Enter a movie title and optional genre filter to get similar recommendations using TF-IDF text similarity combined with a weighted rating quality score.
- **Surprise Me:** Instant random pick from rated titles in the catalog.
- **Session Watchlist:** Save picks you want to revisit during your session.
- **Light & Dark Theme Friendly:** Uses soft, theme-adaptive styling so it stays readable across light and dark modes.

## Project Structure
- `app.py` — Streamlit web application (`FilmRecs — Find what to watch next.`).
- `Movie_Rec_Sys.ipynb` — Jupyter Notebook covering data loading, preprocessing, exploratory data analysis (EDA), and the content-based recommender class.
- `IMDB_10000.csv` — Movie catalog dataset (`title`, `year`, `certificate`, `runtime`, `genre`, `desc`, `rating`, `votes`).
- `requirements.txt` — Python dependencies required to run the app.

## Run Locally
1. Open a terminal in the `FilmRecs` folder.
2. Install dependencies:
   ```bash
   pip install -r requirements.txt