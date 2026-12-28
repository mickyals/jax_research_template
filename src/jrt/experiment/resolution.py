"""Traverse only component slots declared by the interface or registry."""

from collections.abc import Mapping
from difflib import get_close_matches
from inspect import signature

from jrt.problem import evidence_registry

from .config import error, freeze, pointer, thaw


def discover(registries):
    """Complete trusted registration imports before describe or validate."""
    registries = dict(registries)
    if "evidence" not in registries:
        registries["evidence"] = evidence_registry()
    pending = list(registries.values())
    seen = set()
    while pending:
        registry = pending.pop()
        if registry in seen:
            continue
        seen.add(registry)
        for name in registry.select():
            pending.extend(registry.entry(name).components.values())
    return registries


class Resolver:
    """Resolve one private tree, retaining metadata at original source paths."""

    def __init__(self, registries, errors):
        self.registries = registries
        self.errors = errors
        self.entries = {}

    def _unknown(self, path, value, choices):
        matches = get_close_matches(value, choices, n=1) if isinstance(value, str) else []
        hint = (f"Did you mean {matches[0]!r}?" if matches
                else "Choose a registered name or register the component first.")
        self.errors.append(error("REGISTRY_OPTION", path, "Unknown selector.",
                                 choices, value, hint))

    def _options(self, registry, entry, selector, path):
        """Locate signature failures without parsing the registry's display text."""
        description = registry.describe()[entry.name]
        options = description["options"]
        supplied = selector.keys() - {"_target_"}
        missing = set(description["required"]) - supplied
        for key in sorted((supplied - options.keys()) | missing):
            issue = "Missing required option." if key in missing else "Unknown or runtime option."
            hint = "Valid options are " + ", ".join(options) if options else "Remove this option."
            self.errors.append(error("REGISTRY_OPTION", pointer(path, key), issue,
                                     list(options), selector.get(key), hint))
        for key, child in entry.components.items():
            if selector.get(key) is not None:
                self._resolve(child, selector[key], pointer(path, key))

    def _inspect(self, entry, resolved, path):
        self.entries[path] = entry
        for key, rule in entry.metadata.get("options", {}).items():
            if key in resolved:
                for reason in rule.errors_for(resolved[key]):
                    self.errors.append(error("REGISTRY_OPTION", pointer(path, key),
                                             "Invalid option value.", reason, resolved[key],
                                             f"Option {key} {reason}"))
        for key, child in entry.components.items():
            value = resolved.get(key)
            if value is not None:
                self._inspect(child.entry(value["_target_"]), value, pointer(path, key))

    def _resolve(self, registry, selector, path):
        if not isinstance(selector, Mapping):
            self.errors.append(error("REGISTRY_OPTION", path, "Invalid child selector.",
                                     "mapping", selector, "Supply a mapping with _target_."))
            return selector
        name = selector.get("_target_")
        if registry is None or not isinstance(name, str):
            self._unknown(pointer(path, "_target_"), name, registry.select() if registry else [])
            return selector
        try:
            entry = registry.entry(name)
        except KeyError:
            self._unknown(pointer(path, "_target_"), name, registry.select())
            return selector
        try:
            options = registry.resolve(**selector)
        except TypeError:
            count = len(self.errors)
            self._options(registry, entry, selector, path)
            if len(self.errors) == count:
                self.errors.append(error("REGISTRY_OPTION", path, "Cannot bind options.",
                                         list(signature(entry.target).parameters), list(selector),
                                         "Check the registered signature and child selectors."))
            return selector
        # Registry defaults and ordinary mappings are borrowed. Own them before
        # inspecting list-valued children or exposing any resolved options.
        result = thaw(freeze({"_target_": entry.name, **options}))
        self._inspect(entry, result, path)
        return result

    def slot(self, obj, field, path, kind=None):
        child = pointer(path, field)
        if obj.get(field) is not None and child not in self.entries:
            obj[field] = self._resolve(self.registries.get(kind or field), obj[field], child)

    def _list(self, obj, field, path, kind):
        selectors = obj.get(field)
        if selectors is None:
            return
        if not isinstance(selectors, list):
            self.errors.append(error("REGISTRY_OPTION", pointer(path, field), "Invalid list.",
                                     "array", selectors, "Supply a list of selectors."))
            return
        for i, selector in enumerate(selectors):
            obj[field][i] = self._resolve(self.registries.get(kind), selector,
                                          pointer(pointer(path, field), i))

    def resolve(self, doc):
        data = doc["data"]
        for field in ("dataset", "split", "sampler"):
            self.slot(data, field, "/data")
        problem = doc["problem"]
        self.slot(problem, "evidence", "/problem")
        for name, request in problem["requests"].items():
            self.slot(request, "measure", f"/problem/requests/{name}")
        self._list(problem, "constraints", "/problem", "constraint")
        representation = doc["representation"]
        self.slot(representation, "inputs", "/representation")
        targets = representation.get("targets", {})
        for name in targets:
            self.slot(targets, name, "/representation/targets", "target")

        algorithm = doc["algorithm"]
        for kind in ("model", "cost"):
            singular = kind in algorithm
            roles = algorithm if singular else algorithm[kind + "s"]
            prefix = "/algorithm" if singular else f"/algorithm/{kind}s"
            for role in [kind] if singular else roles:
                if kind == "cost" and "_target_" not in roles[role]:
                    roles[role] = {"_target_": "empirical_risk", **roles[role]}
                self.slot(roles, role, prefix, kind)
                if kind == "cost" and roles[role]["_target_"] == "empirical_risk":
                    path = pointer(prefix, role)
                    if path in self.entries:
                        self.slot(roles[role], "loss", path)
                    self._list(roles[role], "penalties", path, "penalty")

        self.slot(algorithm, "procedure", "/algorithm")
        procedure = algorithm["procedure"]
        if procedure["_target_"] == "trainer":
            # The schema declares these slots even if a registration did not
            # attach its own child registry. Never interpret arbitrary options.
            if "/algorithm/procedure" in self.entries:
                for key in ("module", "estimator", "optimiser", "schedule", "early_stopping"):
                    self.slot(procedure, key, "/algorithm/procedure")
            for i, update in enumerate(procedure.get("updates") or []):
                path = f"/algorithm/procedure/updates/{i}"
                self.slot(update, "optimiser", path)
                self.slot(update, "schedule", path)
                self.slot(update["parameters"], "filter", path + "/parameters")

        evaluation = doc["evaluation"]
        for name, spec in evaluation["metrics"].items():
            self.slot(spec, "metric", f"/evaluation/metrics/{name}")
        self.slot(evaluation, "sampler", "/evaluation")
        for kind in ("callback", "logger", "figure"):
            self._list(doc.get("monitor", {}), kind + "s", "/monitor", kind)
