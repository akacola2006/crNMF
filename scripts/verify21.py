"""End-to-end smoke check with generated inputs only. Run from the source tree."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np

from quickstart21 import demo
from crnmf import cli, __version__


def check(condition, description):
    if not condition:
        raise RuntimeError(description)


def verify(root):
    def result(folder):
        path = root / folder
        check((path / "report.html").is_file(), folder + ": HTML report missing")
        check((path / "manifest.json").is_file(), folder + ": manifest missing")
        return json.loads((path / "result.json").read_text(encoding="utf-8"))

    demo(root)
    trained = result("discovery")
    check(trained["version"] == __version__, "Unexpected version")
    check(len(trained["axes"]) == 3, "Unexpected number of axes")
    model = root / "discovery" / "model.json"
    rc = cli.main(["apply", str(root / "test.npz"), "--model", str(model),
                   "--independent", "--out", str(root / "replay")])
    check(rc == 0, "Model replay failed")
    replay = result("replay")
    for a, b in zip(trained["axes"], replay["axes"], strict=True):
        check(a["id"] == b["id"], "Axis order changed")
        np.testing.assert_allclose(a["mean_r"], b["mean_r"], rtol=1e-9, atol=1e-9)
        check(a["relation_status"] == b["relation_status"], "Decision changed")

    loss = 1 / np.sqrt(8)
    for folder, expected in (("pool", (loss, loss, 0)), ("demand", (loss, 0, loss))):
        row = result(folder)["paired_failures"][0]
        observed = [row[k]["value"][1] for k in ("residual_rise", "pool_effect", "demand_effect")]
        np.testing.assert_allclose(observed, expected, atol=1e-6)
    check(result("pool")["model"]["status"] == "candidate", "Missed replacement loss")
    check(result("demand")["model"]["status"] != "candidate", "Demand misclassification")
    check(result("concentration")["model"]["status"] == "concentration_only", "Concentration")
    check(result("longitudinal")["biological_reserve"] == "not_measured", "Reserve overclaim")
    print("PASS: frozen replay, matched failures, concentration and longitudinal scope")


if __name__ == "__main__":
    with TemporaryDirectory() as tmp:
        verify(Path(tmp) / "trial")
