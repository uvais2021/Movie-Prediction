# Movie rating predictor

This React app sends predictions to the existing scikit-learn movie-rating model.

## Project overview

This project predicts a movie rating on a scale from 0 to 10. The user enters genre,
release year, runtime, language, and production type through a React interface. A
Python API trains several machine-learning models, selects the model with the lowest
Mean Absolute Error (MAE), and returns the estimated rating.

The project uses:

- React 19 for the interface
- Vite for frontend development and API proxying
- Python for the prediction backend
- Pandas and NumPy for data processing
- Scikit-learn for model training and prediction
- A CSV dataset containing recent movies

## How the project works

### 1. Data preparation

The API loads `recent_movies_2024_2026.csv` when it starts and removes rows that do not
have a value in `rating_out_of_10`.

The machine-learning features include:

- Release year
- Runtime
- Genre
- Language
- Production type
- Logarithmic vote count
- Logarithmic budget
- Logarithmic box office
- Box-office-to-budget ratio
- Release month encoded as sine and cosine values

The genre, language, production type, content rating and country fields are categorical
features. The project converts these fields into numeric values with one-hot encoding.
Missing numeric values are replaced with the median, and missing categorical values are
replaced with the most common value.

### 2. Model training

`movie_model.py` divides the data into:

- 80% training data
- 20% testing data

It trains and compares four regression algorithms:

- Ridge Regression
- Random Forest
- Extra Trees
- Gradient Boosting

The model with the lowest test MAE is selected automatically. MAE measures how far the
predictions are from the actual ratings, on average.

A model comparison run produced these results:

| Model | MAE | RMSE | R2 |
| --- | ---: | ---: | ---: |
| Random Forest | 0.736420 | 0.892943 | 0.217097 |
| Gradient Boosting | 0.867083 | 1.007378 | 0.003572 |
| Extra Trees | 0.867588 | 1.012281 | -0.006150 |
| Ridge | 0.890747 | 1.015948 | -0.013453 |

In this run, **Random Forest** was selected because it had the lowest MAE. Its average
prediction error was approximately 0.74 rating points.

### 3. Frontend request flow

`src/App.jsx` loads the model options when the page starts:

```text
GET /api/options
```

The API returns supported genres, languages, production types, release years and model
information.

When the user submits the form, React sends a POST request to the API:

```json
{
  "genre": "Comedy",
  "release_year": 2025,
  "runtime_minutes": 120,
  "language": "English",
  "production_type": "Studio"
}
```

The request is sent to:

```text
POST /api/predict
```

The API validates the values, constructs a prediction row, and sends it to the selected
model. The estimated rating is clipped to the range 0–10 and returned to React.

### 4. Frontend response

The API response includes the rating and model details:

```json
{
  "rating": 7.65,
  "model": "Random Forest",
  "mae": 0.74
}
```

React then displays the estimated rating in the result card.

## Missing form fields

The form does not collect every field present in the training dataset. Values that the
user cannot enter are supplied from the training data:

- Vote count: median value
- Budget: median value
- Box office: median value
- Release month: median value
- Country: most common value
- Content rating: most common value

This limitation should be considered when interpreting predictions. The result is an
estimate based on limited user input, not a guarantee of the actual audience rating.

## Project files

- `src/App.jsx` - React form, API requests and result display
- `src/main.jsx` - React application entry point
- `src/styles.css` - Interface styling and responsive layout
- `movie_model.py` - Feature preparation, model training and prediction
- `app_server.py` - Python HTTP server and API validation
- `Movie prediction.py` - Command-line model comparison utility
- `vite.config.js` - Vite configuration and `/api` proxy
- `recent_movies_2024_2026.csv` - Movie training dataset
- `recent_movies_2024_2026.json` - JSON copy of recent movie data
- `index.html` - HTML entry page

## Run locally

1. In one terminal, start the Python API:

   ```powershell
   & '.venv\Scripts\python.exe' app_server.py
   ```

   The API trains and selects a model from `recent_movies_2024_2026.csv` when it starts.

2. In another terminal, install the frontend dependencies once and start Vite:

   ```powershell
   npm install
   npm run dev
   ```

3. Open the local URL printed by Vite.

The form limits genre, language, and release year to values represented in the training data. Since the form does not collect votes, budget, box office, release month, country, or content rating, predictions use the training set's median or most common value for those fields.
