"""Execute the original M1 notebook cells twice with no live fit crossing sessions."""

import json
from pathlib import Path
import subprocess
import sys

import jrt


ROOT = Path(__file__).resolve().parents[2]


def test_original_m1_rerun_both_ridge_procedures_from_folder(tmp_path):
    path = ROOT / "notebooks/tutorials/02_ridge_recovery.ipynb"
    cells = {c["id"]: "".join(c["source"]) for c in json.loads(path.read_text())["cells"]}
    for names in (("inputs", "fit"), ("inputs", "refit", "compare")):
        script = "import sys\nsys.path.insert(0, sys.argv[1])\n" + cells["inputs"]
        script += "\nfolder = Path(sys.argv[2])\n"
        for name in names[1:]:
            script += cells[name] + "\n"
        result = subprocess.run([sys.executable, "-I", "-c", script,
                                 str(Path(jrt.__file__).parents[1]), str(tmp_path)],
                                cwd=ROOT, capture_output=True, text=True, timeout=90)
        assert result.returncode == 0, result.stderr
        if "refit" in names:
            assert "qr completed 0" in result.stdout and "sgd completed 1000" in result.stdout


def test_rerun_rejects_different_evidence_before_starting_a_fit(tmp_path):
    import pytest
    from jrt.experiment import Experiment

    declaration = ROOT / "docs/jrt-v3/Specifications/JRT-v3-phase-2-examples.yaml"
    study = Experiment(declaration, name="housing_linear")
    data = study.to_config()["data"]
    data["bindings"] = {"price": "sale_price_cad"}
    data["dataset"]["path"] = "../Worked-example/houses-a.csv"
    original = study.replace(data=data).run(run_dir=tmp_path / "record", retain_predictions=False)
    record = json.loads(Path(original.artifacts["manifest"]).read_text())
    assert record["results"]["predictions"] is None and record["results"]["absence_reason"]
    assert "latest" not in original.artifacts
    repeat = Experiment.rerun(tmp_path / "record", base_dir=declaration.parent, run_dir=tmp_path / "refit")
    assert repeat.fitted == original.fitted and repeat.predictions is None
    record["identity"]["data"] = "incompatible"
    changed = tmp_path / "different.json"
    changed.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="Rerun inputs"):
        Experiment.rerun(changed, base_dir=declaration.parent, run_dir=tmp_path / "unopened")
    assert not (tmp_path / "unopened").exists()
