import json
import logging
import math
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from movie_model import predict_rating, train_model


HOST = "127.0.0.1"
PORT = 8000


def _json_bytes(payload):
    return json.dumps(payload).encode("utf-8")


def _whole_number(value, name):
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a whole number.")
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a whole number.") from None
    if not math.isfinite(number) or not number.is_integer():
        raise ValueError(f"{name} must be a whole number.")
    return int(number)


class MoviePredictionHandler(BaseHTTPRequestHandler):
    trained = None

    def _send_json(self, status, payload):
        body = _json_bytes(payload)
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/api/options":
            self._send_json(
                200,
                {
                    "model": self.trained["model_name"],
                    "metrics": self.trained["metrics"],
                    "options": self.trained["options"],
                    "training_rows": self.trained["training_rows"],
                },
            )
            return
        if self.path == "/api/health":
            self._send_json(200, {"status": "ready"})
            return
        self._send_json(404, {"error": "Not found."})

    def do_POST(self):
        if self.path != "/api/predict":
            self._send_json(404, {"error": "Not found."})
            return

        try:
            content_length = int(self.headers.get("Content-Length", "0"))
            if content_length <= 0 or content_length > 16_384:
                raise ValueError("Request body must be between 1 and 16 KB.")
            payload = json.loads(self.rfile.read(content_length))
            values = self._validate(payload)
            rating = predict_rating(
                self.trained["model"], values, self.trained["defaults"]
            )
        except (json.JSONDecodeError, UnicodeDecodeError):
            self._send_json(400, {"error": "Request body must be valid JSON."})
            return
        except ValueError as error:
            self._send_json(400, {"error": str(error)})
            return
        except Exception:
            logging.exception("Prediction failed")
            self._send_json(500, {"error": "The model could not make a prediction."})
            return

        self._send_json(
            200,
            {
                "rating": round(rating, 2),
                "model": self.trained["model_name"],
                "mae": round(self.trained["metrics"]["MAE"], 2),
            },
        )

    def _validate(self, payload):
        if not isinstance(payload, dict):
            raise ValueError("Request body must be a JSON object.")

        year = _whole_number(payload.get("release_year"), "Release year")
        runtime = _whole_number(payload.get("runtime_minutes"), "Runtime")
        min_year, max_year = self.trained["options"]["year_range"]
        if not min_year <= year <= max_year:
            raise ValueError(f"Release year must be between {min_year} and {max_year}.")
        if not 30 <= runtime <= 360:
            raise ValueError("Runtime must be between 30 and 360 minutes.")

        for field, option_name, label in [
            ("genre", "genres", "Genre"),
            ("language", "languages", "Language"),
            ("production_type", "production_types", "Production type"),
        ]:
            if payload.get(field) not in self.trained["options"][option_name]:
                raise ValueError(f"Choose a supported {label.lower()}.")

        return {
            "release_year": year,
            "runtime_minutes": runtime,
            "genre": payload["genre"],
            "language": payload["language"],
            "production_type": payload["production_type"],
        }


def main():
    print("Training and selecting the best movie-rating model...")
    MoviePredictionHandler.trained = train_model()
    print(
        f"Ready: {MoviePredictionHandler.trained['model_name']} "
        f"(test MAE {MoviePredictionHandler.trained['metrics']['MAE']:.2f})"
    )
    server = ThreadingHTTPServer((HOST, PORT), MoviePredictionHandler)
    print(f"API listening at http://{HOST}:{PORT}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down movie prediction API.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
