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
    if data["dataset"]["_target_"] == "housing" and metadata["/algorithm/procedure"].get("housing"):
        _housing(doc, reject)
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


def _housing(doc, reject):
    """Check the concrete price contract before opening a reader."""
    data, problem = doc["data"], doc["problem"]
    evidence = problem["evidence"]
    procedure = doc["algorithm"]["procedure"]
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
               target, "Match the target space to the housing model.")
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
        reject("/algorithm/cost/loss", "mse", loss, "Use a scalar price loss.")
    if penalties and (network or standardize or len(penalties) != 1):
        reject("/algorithm/cost/penalties", "one ridge penalty on unscaled slopes", penalties,
               "Use one slope penalty and unscaled inputs for this comparison.")
    if evidence["_target_"] != "paired" or evidence.get("reference") != "price":
        reject("/problem/evidence", "paired inputs and price", evidence,
               "Use the logical price reference in CAD.")
        return
    if (not isinstance(inputs, list) or not inputs or
            any(not isinstance(name, str) or name in ("house_id", "price") for name in inputs)):
        reject("/problem/evidence/inputs", "independent coordinates", inputs,
               "Keep the house key and price separate.")
        return
    if not isinstance(standardize, list) or not all(name in inputs for name in standardize):
        reject("/representation/inputs/standardize", inputs, standardize,
               "Select coordinates from the evidence inputs.")
    names = ("house_id", *inputs, "price")
    if data["split"]["_target_"] == "catalogue":
        field = data["split"]["partition"]
        if field in names:
            reject("/data/split/partition", "separate membership field", field,
                   "Keep partition information outside the features, key and reference.")
        names = (*names, field)
    bindings = data.get("bindings", {})
    columns = [bindings.get(name, name) for name in names]
    if set(bindings) - set(names) or len(columns) != len(set(columns)):
        reject("/data/bindings", names, bindings, "Map each role to a distinct column.")
    requests = problem["requests"]
    if list(requests) != ["prediction"]:
        reject("/problem/requests", ["prediction"], list(requests),
               "Supply one price prediction.")
        return
    request = requests["prediction"]
    for name, expected in (("key", ["house_id"]), ("quantity", "price"), ("unit", "CAD"),
                           ("estimand", "mean"), ("measure", {"_target_": "uniform_items"})):
        if request.get(name) != expected:
            reject("/problem/requests/prediction/" + name, expected, request.get(name),
                   "Match the housing price contract.")
    for parent, item, key in (("/evaluation", doc["evaluation"], "draws"),
                              ("/evaluation", doc["evaluation"], "sampler"),
                              ("/problem", problem, "constraints"),
                              ("", doc, "monitor")):
        if item.get(key):
            reject(parent + "/" + key, "absent", item[key],
                   "This option is unavailable for housing fits.")
