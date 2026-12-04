"""Validate the scientific declarations shared by the CLI and queue before data access."""


def validate_dataset_contract(cfg, *, classification=False):
    """Absence of the opt-in dataset contract selects the historical numeric decoder."""
    if classification:
        task = cfg["task_type"]
        labels = cfg.get("class_order")
        if task not in ("binary_classification", "multiclass_classification"):
            raise ValueError("classification requires a binary or multiclass task")
        if (not isinstance(labels, list)
                or not all(isinstance(s, str) and s.strip() == s and s for s in labels)
                or len(set(labels)) != len(labels)
                or (len(labels) != 2 if task == "binary_classification" else len(labels) < 3)):
            raise ValueError("declare a unique ordered vocabulary matching the classification task")
        if cfg.get("cold_start") != "random":
            raise ValueError("a random one-class fallback must be declared")
    elif cfg["task_type"] != "regression":
        raise ValueError("the available learner and metrics support numeric regression only")
    if "dataset_contract" not in cfg:
        return

    contract = cfg["dataset_contract"]
    if not isinstance(contract, dict):
        raise ValueError("dataset_contract must be an object")
    version = contract.get("schema_version")
    if type(version) is not int or version not in (1, 2):
        raise ValueError("unsupported dataset_contract schema_version (expected integer 1 or 2)")
    keys = {"schema_version", "features", "missing_values", "target_availability", "deployment_population"}
    if set(contract) != keys:
        raise ValueError(f"dataset_contract requires exactly these fields: {sorted(keys)}")

    roles = cfg["columns"]
    if not isinstance(roles, dict) or set(roles) - {"features", "target", "id", "group", "declared_outputs", "ignored"}:
        raise ValueError("unsupported column roles for dataset_contract")
    names = roles.get("features")
    if not isinstance(names, list) or not names or not all(isinstance(n, str) for n in names):
        raise ValueError("columns.features must be a nonempty list of feature names")
    features = contract["features"]
    if not isinstance(features, dict) or set(features) != set(names):
        raise ValueError("dataset_contract.features must declare exactly the selected input columns")
    for name in names:
        feature = features[name]
        if not isinstance(feature, dict) or set(feature) != {"type", "available_at_prediction"}:
            raise ValueError(f"declare type and available_at_prediction for feature {name!r}")
        allowed_types = ("numeric", "categorical") if version == 2 else ("numeric",)
        if feature["type"] not in allowed_types:
            raise ValueError(f"unsupported feature type for {name!r}: expected {allowed_types}")
        if feature["available_at_prediction"] is not True:
            raise ValueError(f"feature {name!r} must be available at prediction time")
    missing_options = ("reject", "impute") if version == 2 else ("reject",)
    if contract["missing_values"] not in missing_options:
        raise ValueError(f"missing_values must be one of {missing_options}")
    if contract["target_availability"] != "on_reveal":
        raise ValueError("pool targets require target_availability=on_reveal")
    expected = "new_groups" if roles.get("group") else "new_observations"
    if contract["deployment_population"] != expected:
        raise ValueError(f"deployment_population must be {expected!r} for the configured group role")
