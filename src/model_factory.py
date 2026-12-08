"""Construct estimators from published model configurations."""

import importlib

def load_class(full_class_string):
    """Dynamically import a class from a string like 'sklearn.ensemble.BaggingClassifier'."""
    module_name, class_name = full_class_string.rsplit(".", 1)
    module = importlib.import_module(module_name)
    return getattr(module, class_name)

def build_model(model_cfg):
    """Recursively build a model (or nested model) from config dictionary."""
    ModelClass = load_class(model_cfg["class"])
    params = model_cfg.get("params", {}).copy()

    # Handle estimator with default parameters (supports nested definition)
    if "estimator" in params:
        estimator = params["estimator"]
        if isinstance(estimator, str):
            params["estimator"] = load_class(estimator)()
        elif isinstance(estimator, dict):
            params["estimator"] = build_model(estimator)

    return ModelClass(**params)
