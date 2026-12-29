"""Compare known requirements without inferring any observation-dependent facts."""

from math import isclose

from jrt.representation.classification import class_count

from .config import error


def roles(algorithm, kind):
    """Name a singular role without changing the path in the submitted study."""
    if kind in algorithm:
        return {"default": algorithm[kind]}
    return algorithm.get(kind + "s", {})


def _role_path(algorithm, kind, role):
    return f"/algorithm/{kind}" if kind in algorithm else f"/algorithm/{kind}s/{role}"


def compatibility(doc, metadata):
    """Report contradictions between resolved roles before any factory runs."""
    issues = []

    def reject(path, expected, actual, hint):
        issues.append(error("INCOMPATIBLE", path, "Incompatible declaration.",
                            expected, actual, hint))

    data = doc["data"]
    split = data["split"]
    if metadata["/data/split"].get("fractions"):
        total = sum(split[part] for part in ("train", "validation", "test"))
        if not isclose(total, 1, abs_tol=1e-12, rel_tol=0):
            reject("/data/split", 1, total, "Make the split fractions sum to one.")
        for part in dict.fromkeys(("train", doc["evaluation"]["split"])):
            if not split[part]:
                reject("/data/split/" + part, "positive", 0, "Assign rows to this partition.")
    sampler = data.get("sampler", {})
    counts = sampler.get("per_batch")
    if counts is not None and (
        not isinstance(counts, dict)
        or any(type(n) is not int or n < 0 for n in counts.values())
        or sum(counts.values()) != data["batch_size"]
    ):
        reject("/data/sampler/per_batch", data["batch_size"], counts,
               "Make the observed counts sum to batch_size. Exclude domain draws.")

    evidence = doc["problem"]["evidence"]
    if evidence["_target_"] == "paired":
        inputs = evidence.get("inputs", [])
        reference = evidence.get("reference")
        if reference in inputs:
            reject("/problem/evidence/inputs", "independent evidence", inputs,
                   "Keep the reference out of every predictor input.")
        if split["_target_"] == "catalogue":
            field = split["partition"]
            if field in inputs or field == reference or any(
                    field in request["key"] for request in doc["problem"]["requests"].values()):
                reject("/data/split/partition", "separate membership field", field,
                       "Keep partition information outside the features, key and reference.")
    dataset = metadata["/data/dataset"]
    if dataset.get("table") and metadata["/algorithm/procedure"].get("scalar_fit"):
        _scalar_fit(doc, dataset.get("request"), reject)
    if metadata["/representation/inputs"].get("grid") and evidence["_target_"] == "paired":
        channels = doc["representation"]["inputs"]["channels"]
        inputs = evidence.get("inputs", [])
        if any(name not in inputs or name == evidence.get("reference") for name in channels):
            reject("/representation/inputs/channels", inputs, channels,
                   "Select grid channels from the input evidence and exclude the reference.")

    requests = doc["problem"]["requests"]
    for name, request in requests.items():
        measure = request.get("measure", {})
        if "key" in measure and measure["key"] not in request["key"]:
            reject(f"/problem/requests/{name}/measure/key", request["key"], measure["key"],
                   "Select a grouping field from the answer key.")
    for name, transform in doc["representation"].get("targets", {}).items():
        path = f"/representation/targets/{name}"
        if name not in requests:
            reject(path, list(requests), name, "Choose a declared request.")
        elif "key" in transform and transform["key"] not in requests[name]["key"]:
            reject(path + "/key", requests[name]["key"], transform["key"],
                   "Use a key belonging to the mapped request.")
        elif transform["_target_"] == "class_index":
            if (evidence["_target_"] == "paired"
                    and evidence.get("reference") in requests[name]["key"]):
                reject(f"/problem/requests/{name}/key", "item key", requests[name]["key"],
                       "Keep the class label separate from the item key.")
            _class_axis(requests[name], metadata, reject)

    metrics = doc["evaluation"]["metrics"]
    for name, metric in metrics.items():
        path = f"/evaluation/metrics/{name}"
        answer = metric["answer"]
        if answer not in requests:
            reject(path + "/answer", list(requests), answer, "Select a declared answer.")
            continue
        requirements = metadata[path + "/metric"]
        for field in ("estimand", "unit"):
            allowed = requirements.get(field + "s")
            value = requests[answer].get(field)
            if allowed and value is not None and value not in allowed:
                reject(path + "/answer", allowed, value, f"Check the answer's {field}.")

    algo = doc["algorithm"]
    procedure = algo["procedure"]
    root = "/algorithm/procedure"
    if procedure["_target_"] == "least_squares" and metadata["/algorithm/model"].get("linear") is False:
        reject("/algorithm/model", "linear", algo["model"]["_target_"],
               "Choose a linear model or a compatible fitting procedure.")

    models = roles(algo, "model")
    costs = roles(algo, "cost")
    for role, model in models.items():
        if role not in costs:
            continue
        output = model.get("output")
        loss = _role_path(algo, "cost", role) + "/loss"
        required = metadata.get(loss, {}).get("output")
        if required and output is not None and required != output:
            reject(_role_path(algo, "model", role) + "/output", required, output,
                   "Match model and loss conventions.")

    if procedure["_target_"] != "trainer":
        return issues
    for role in metadata.get(root + "/module", {}).get("roles", ()):
        for kind, named in (("model", models), ("cost", costs)):
            if role not in named:
                field = kind if kind in algo else kind + "s"
                reject("/algorithm/" + field, role, list(named), "Supply the required module role.")
    controls = {field: procedure.get(field) for field in ("checkpoint", "early_stopping", "schedule")}
    for i, update in enumerate(procedure.get("updates") or []):
        controls[f"updates/{i}/schedule"] = update.get("schedule")
        owner = update["parameters"]["model"]
        if owner not in models:
            reject(f"{root}/updates/{i}/parameters/model", list(models), owner,
                   "Choose an existing model role.")
    allowed = metadata.get(root + "/estimator", {}).get("costs")
    if allowed:
        for role, cost in costs.items():
            if cost["_target_"] not in allowed:
                path = _role_path(algo, "cost", role)
                reject(path, allowed, cost["_target_"], "Match the estimator to the criterion.")

    split = data["split"]
    for field, control in controls.items():
        monitor = (control or {}).get("monitor")
        if monitor is None:
            continue
        choices = [f"val/{name}" for name in metrics]
        if monitor not in choices or split.get("validation") == 0:
            reject(f"{root}/{field}/monitor", choices, monitor,
                   "Use a declared metric on an available validation split.")
    return issues


def _class_axis(request, metadata, reject):
    """Compare a known single-model width with the catalogue before construction."""
    attributes = metadata["/data/dataset"].get("attributes")
    if attributes is None:
        return  # Catalogue facts still require binding.
    quantity = request["quantity"]
    try:
        count = class_count(attributes.get(quantity))
    except ValueError as error:
        reject("/data/dataset", "declared classes", quantity, str(error))
        return
    width = metadata.get("/algorithm/model", {}).get("output_width")
    if width is not None and (type(width) is not int or width != count):
        reject("/algorithm/model", count, width, "Supply one logit for every declared class.")


def _scalar_fit(doc, declared, reject):
    """Check the supported single-response regression roles before reading."""
    data, problem = doc["data"], doc["problem"]
    evidence = problem["evidence"]
    procedure = doc["algorithm"]["procedure"]
    for role in ("model", "cost"):
        if role not in doc["algorithm"]:
            reject(f"/algorithm/{role}s", f"one {role}", list(doc["algorithm"][role + "s"]),
                   "Select a single model and cost for the scalar fit.")
            return
    iterative = procedure["_target_"] == "trainer"
    if iterative and procedure["module"]["_target_"] == "gradient" and not procedure["estimator"]:
        reject("/algorithm/procedure/estimator", "scalar estimator", None,
               "Select empirical_mean or use the supervised preset.")
    if data.get("sampler") and not iterative:
        reject("/data/sampler", "absent", data["sampler"], "Use a trainer for epoch sampling.")
    inputs = evidence.get("inputs", [])
    vector = doc["representation"]["inputs"]
    standardize = vector.get("standardize", [])
    categorical = vector.get("one_hot", [])
    network = doc["algorithm"]["model"]["_target_"] == "mlp"
    target = doc["representation"].get("targets", {}).get("prediction", {}).get("_target_", "identity")
    if network != (target == "standardize"):
        reject("/representation/targets/prediction", "standardize" if network else "identity",
               target, "Match the target space to the regression model.")
    if categorical and (not network or not set(categorical) <= set(inputs)
                        or set(categorical) & set(standardize)):
        reject("/representation/inputs/one_hot", "unscaled MLP inputs", categorical,
               "Select distinct categorical coordinates from the evidence.")
    if bool(categorical) != (vector.get("unknown_category") == "error"):
        reject("/representation/inputs/unknown_category", "error with one_hot",
               vector.get("unknown_category"), "Supply the error policy with categorical inputs.")
    penalties = doc["algorithm"]["cost"].get("penalties")
    loss = doc["algorithm"]["cost"].get("loss", {}).get("_target_")
    if loss == "cross_entropy_logits":
        reject("/algorithm/cost/loss", "mse", loss, "Use a scalar regression loss.")
    if penalties and (network or standardize or len(penalties) != 1):
        reject("/algorithm/cost/penalties", "one ridge penalty on unscaled slopes", penalties,
               "Use one slope penalty and unscaled inputs for this comparison.")
    requests = problem["requests"]
    if list(requests) != ["prediction"]:
        reject("/problem/requests", ["prediction"], list(requests), "Supply one prediction.")
        return
    request = requests["prediction"]
    expected = {"estimand": "mean", "measure": {"_target_": "uniform_items"}}
    if declared is not None:
        expected.update(key=list(declared.key), quantity=declared.quantity, unit=declared.unit)
    for name, value in expected.items():
        if request.get(name) != value:
            reject("/problem/requests/prediction/" + name, value, request.get(name),
                   "Match the declared scalar response.")
    if len(request["key"]) != 1:
        reject("/problem/requests/prediction/key", "one key", request["key"],
               "Select one scalar item key.")
        return
    key, = request["key"]
    reference = request["quantity"]
    if (evidence["_target_"] != "paired" or evidence.get("reference") != reference
            or key == reference):
        reject("/problem/evidence", "paired inputs and requested response", evidence,
               "Use a separate reference matching the requested quantity.")
        return
    if key in inputs:
        reject("/problem/evidence/inputs", "independent coordinates", inputs,
               "Keep the item key separate.")
    if not isinstance(standardize, list) or not all(name in inputs for name in standardize):
        reject("/representation/inputs/standardize", inputs, standardize,
               "Select coordinates from the evidence inputs.")
    names = (key, *inputs, reference)
    if data["split"]["_target_"] == "catalogue":
        names = (*names, data["split"]["partition"])
    bindings = data.get("bindings", {})
    columns = [bindings.get(name, name) for name in names]
    if set(bindings) - set(names) or len(set(names)) != len(set(columns)):
        reject("/data/bindings", names, bindings, "Map each role to a distinct column.")
    for parent, item, key in (("/evaluation", doc["evaluation"], "draws"),
                              ("/evaluation", doc["evaluation"], "sampler"),
                              ("/problem", problem, "constraints"),
                              ("", doc, "monitor")):
        if item.get(key):
            reject(parent + "/" + key, "absent", item[key],
                   "This option is unavailable for scalar fits.")
