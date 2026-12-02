from pathlib import Path

from spin.model import Model

filename = Path(__file__).resolve().parents[1] / "samples/3p16_10x10_100/model.npz"
model = Model.load(filename)
print(
    f"{len(model.ensemble)} configurations, "
    f"mean energy per spin {model.energies.mean():.3f}"
)
