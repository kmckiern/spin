from pathlib import Path

from spin.model import Model


def main() -> None:
    ensemble_size = 250
    directory = (
        Path(__file__).resolve().parents[1] / "samples" / f"3p16_40x40_{ensemble_size}"
    )
    filename = directory / "model_0.pkl"
    if filename.exists():
        return

    model = Model(T=3.16, geometry=(40, 40), seed=2026)
    model.generate_ensemble(ensemble_size)
    directory.mkdir(parents=True, exist_ok=True)
    model.save_model(filename)


if __name__ == "__main__":
    main()
