"""ARC-02 runs the source or wheel under test in isolated interpreters."""

import json
from pathlib import Path
import subprocess
import sys


def _execute_jobs():
    from jrt.run import DirectJob, FitReport, IterativeJob, StepResult, execute

    calls = []
    common = dict(split="test", evaluate=lambda split: {"count": len(calls)},
                  export=lambda: tuple(calls), close=lambda: calls.append("close"))
    direct = DirectJob(solve=lambda: calls.append("solve") or FitReport("solved"), **common)
    iterative = IterativeJob(batches=lambda epoch: iter((1, 2)), max_epochs=1,
                             step=lambda batch: calls.append(batch) or StepResult(1), **common)
    assert execute(direct).fitted == ("solve",)
    assert execute(iterative).progress.steps == 2
    assert calls == ["solve", "close", 1, 2, "close"]


def _declare():
    from jrt.datamodel import Attribute, Dataset, Table
    from jrt.problem import Request
    from jrt.representation import Representation

    table = Table("Items", {"id": Attribute("categorical", meaning="Item")}, key=("id",))
    catalogue = Dataset(availability="static", parts={"items": table})
    request = Request(quantity="price", key=("id",), estimand="mean")
    mapping = Representation(inputs={"_target_": "vector"}, targets={})
    assert catalogue.parts["items"].key == request.key
    assert mapping.target_for("price") is None


def _trace(case):
    import jrt

    # Under the wheel check the root is a .whl file. Never fall back to
    # an editable installation in the child.
    root = Path(jrt.__file__).parents[1]
    child = subprocess.run(
        [sys.executable, "-I", "-S", "-B", __file__, str(root), case],
        text=True, capture_output=True, timeout=30,
    )
    assert child.returncode == 0, child.stdout + child.stderr
    trace = json.loads(child.stdout)
    print(case, trace)
    assert not trace["device"], trace
    return {name.split(".")[1] for name in trace["jrt"] if "." in name}


def test_host_executes_both_routes_with_only_utils():
    packages = _trace("host")
    assert "run" in packages and packages <= {"run", "utils"}


def test_real_declarations_leave_the_device_runtime_uninitialised():
    assert {"datamodel", "problem", "representation"} <= _trace("declarations")


if __name__ == "__main__":
    # A finder also sees a dynamic import that catches ImportError or
    # removes its module before the final sys.modules check.
    seen = set()

    class Trace:
        def find_spec(self, fullname, path, target=None):
            seen.add(fullname)

    sys.path.insert(0, sys.argv[1])
    sys.meta_path.insert(0, Trace())
    {"host": _execute_jobs, "declarations": _declare}[sys.argv[2]]()
    seen.update(sys.modules)
    print(json.dumps({
        "jrt": sorted(n for n in seen if n == "jrt" or n.startswith("jrt.")),
        "device": sorted(n for n in seen if n.partition(".")[0] in {"jax", "jaxlib", "flax", "nnx"}),
    }))
