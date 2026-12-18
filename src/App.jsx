import { useEffect, useState } from "react";

const initialForm = {
  genre: "Comedy",
  release_year: "",
  runtime_minutes: "",
  language: "",
  production_type: "Independent",
};

function App() {
  const [form, setForm] = useState(initialForm);
  const [modelInfo, setModelInfo] = useState(null);
  const [connectionError, setConnectionError] = useState("");
  const [prediction, setPrediction] = useState(null);
  const [error, setError] = useState("");
  const [submitting, setSubmitting] = useState(false);

  useEffect(() => {
    let active = true;
    let retryTimer;

    async function loadOptions() {
      try {
        const response = await fetch("/api/options");
        if (!response.ok) throw new Error("The prediction service is unavailable.");
        const data = await response.json();
        if (!active) return;
        setModelInfo(data);
        setConnectionError("");
        setForm((current) => ({
          ...current,
          genre: data.options.genres.includes(current.genre)
            ? current.genre
            : data.options.genres[0],
          language: data.options.languages.includes(current.language)
            ? current.language
            : data.options.languages[0],
        }));
      } catch {
        if (!active) return;
        setConnectionError(
          "Model service is offline. Start the Python API to enable predictions.",
        );
        retryTimer = window.setTimeout(loadOptions, 3000);
      }
    }

    loadOptions();
    return () => {
      active = false;
      window.clearTimeout(retryTimer);
    };
  }, []);

  function updateField(event) {
    const { name, value } = event.target;
    setForm((current) => ({ ...current, [name]: value }));
    setPrediction(null);
    setError("");
  }

  async function handleSubmit(event) {
    event.preventDefault();
    setSubmitting(true);
    setPrediction(null);
    setError("");

    try {
      const response = await fetch("/api/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          ...form,
          release_year: Number(form.release_year),
          runtime_minutes: Number(form.runtime_minutes),
        }),
      });
      const data = await response.json();
      if (!response.ok) throw new Error(data.error || "Prediction failed.");
      setPrediction(data);
    } catch (requestError) {
      setError(requestError.message || "Could not reach the prediction service.");
    } finally {
      setSubmitting(false);
    }
  }

  const yearRange = modelInfo?.options.year_range;
  const validYear =
    form.release_year !== "" &&
    Number(form.release_year) >= (yearRange?.[0] ?? 2024) &&
    Number(form.release_year) <= (yearRange?.[1] ?? 2026);
  const validRuntime =
    form.runtime_minutes !== "" &&
    Number(form.runtime_minutes) >= 30 &&
    Number(form.runtime_minutes) <= 360;
  const canPredict =
    modelInfo &&
    validYear &&
    validRuntime &&
    form.genre &&
    form.language &&
    form.production_type &&
    !submitting;

  return (
    <main className="page">
      <section className="predict-card" aria-labelledby="page-title">
        <h1 id="page-title">Predict Movie Rating</h1>
        <p className="intro">Enter movie information to estimate its rating.</p>

        <form onSubmit={handleSubmit}>
          <div className="form-grid">
            <label className="field">
              <span>Movie Genre</span>
              <select
                name="genre"
                value={form.genre}
                onChange={updateField}
                required
                disabled={!modelInfo}
              >
                {modelInfo?.options.genres.map((genre) => (
                  <option key={genre} value={genre}>
                    {genre}
                  </option>
                ))}
              </select>
            </label>

            <label className="field">
              <span>Release Year</span>
              <select
                name="release_year"
                value={form.release_year}
                onChange={updateField}
                required
              >
                <option value="" disabled>Select a year</option>
                {[2024, 2025, 2026].map((year) => (
                  <option key={year} value={year}>
                    {year}
                  </option>
                ))}
              </select>
            </label>

            <label className="field">
              <span>Runtime (minutes)</span>
              <input
                type="number"
                name="runtime_minutes"
                min="30"
                max="360"
                step="1"
                value={form.runtime_minutes}
                onChange={updateField}
                placeholder="e.g. 145"
                required
              />
            </label>

            <label className="field">
              <span>Language</span>
              <select
                name="language"
                value={form.language}
                onChange={updateField}
                required
                disabled={!modelInfo}
              >
                {modelInfo?.options.languages.map((language) => (
                  <option key={language} value={language}>
                    {language}
                  </option>
                ))}
              </select>
            </label>

            <label className="field field-wide">
              <span>Production Type</span>
              <select
                name="production_type"
                value={form.production_type}
                onChange={updateField}
                required
                disabled={!modelInfo}
              >
                {modelInfo?.options.production_types.map((type) => (
                  <option key={type} value={type}>
                    {type}
                  </option>
                ))}
              </select>
            </label>
          </div>

          <button type="submit" disabled={!canPredict}>
            {submitting ? "Predicting..." : "Predict Movie Rating"}
          </button>
        </form>

        {error && (
          <p className="message error" role="alert">
            {error}
          </p>
        )}
        {connectionError && !modelInfo && (
          <p className="message connection" role="status">
            {connectionError}
          </p>
        )}
        {prediction && (
          <div className="result" role="status" aria-live="polite">
            <span className="result-label">Estimated rating</span>
            <strong>
              {prediction.rating.toFixed(1)}
              <span className="result-scale"> / 10</span>
            </strong>
            {/* <span className="result-detail">
              {prediction.model} model · test MAE {prediction.mae}
            </span> */}
          </div>
        )}

        {/* <p className="footnote">
          {modelInfo
            ? `Connected to the ${modelInfo.model} model. Vote count, budget, box office, release month, country, and content rating use dataset medians or the most common value.`
            : "Predictions are connected to the trained movie-rating model."}
        </p> */}
      </section>
    </main>
  );
}

export default App;
