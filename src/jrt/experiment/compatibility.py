"""Compare known requirements without inferring any observation-dependent facts."""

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
    sampler = data.get("sampler", {})
    counts = sampler.get("per_batch")
    if counts is not None and (
        not isinstance(counts, dict)
        or any(type(n) is not int or n < 0 for n in counts.values())
        or sum(counts.values()) != data["batch_size"]
    ):
        reject("/data/sampler/per_batch", data["batch_size"], counts,
               "Make the observed counts sum to batch_size. Exclude domain draws.")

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
