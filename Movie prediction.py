from movie_model import train_model


if __name__ == "__main__":
    trained = train_model()
    print("\nMODEL COMPARISON")
    print(
        "\n".join(
            f"{result['Model']:<20} MAE: {result['MAE']:.6f}  "
            f"RMSE: {result['RMSE']:.6f}  R2: {result['R2']:.6f}"
            for result in trained["results"]
        )
    )
    print(f"\nBest Model: {trained['model_name']}")
