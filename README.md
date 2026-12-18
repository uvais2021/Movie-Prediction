# Movie rating predictor

This React app sends predictions to the existing scikit-learn movie-rating model.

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
