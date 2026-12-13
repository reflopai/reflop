# SPDX-License-Identifier: Apache-2.0
from .paths import matches


def classify(item, paths, config):
    """Suggest labels for a PR from its changed paths only; titles and descriptions are ignored."""
    current = {label["name"] for label in item["labels"]}
    labels = {
        label for label, prefixes in config["components"].items()
        if any(matches(path, prefix) for path in paths for prefix in prefixes)
    }
    if current & set(config["type_labels"]):
        return labels
    if paths and all(any(matches(path, rule) for rule in config["documentation_paths"]) for path in paths):
        return labels | {"documentation"}
    if any(matches(path, rule) for path in paths for rule in config["dependency_paths"]):
        return labels | {"dependencies"}
    return labels
