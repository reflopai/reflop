# SPDX-License-Identifier: Apache-2.0
import re

from .paths import matches


def term_matches(text, term):
    phrase = r"[\s_.-]+".join(re.escape(word) for word in term.split())
    return re.search(rf"(?<![\w]){phrase}(?![\w])", text, re.IGNORECASE) is not None


def classify(item, kind, paths, config):
    title = item["title"]
    body = (item.get("body") or "")[:4096]
    current = {label["name"] for label in item["labels"]}
    labels = set()
    for label, rules in config["components"].items():
        if (
            any(matches(path, rule) for path in paths for rule in rules["paths"])
            or any(term_matches(title, term) for term in rules["terms"])
            or (kind == "issue" and any(term_matches(body, term) for term in rules["terms"]))
        ):
            labels.add(label)

    types = config["types"]
    if current & types.keys():
        return labels
    if paths and all(any(matches(path, rule) for rule in config["documentation_paths"]) for path in paths):
        return labels | {"documentation"}
    if any(matches(path, rule) for path in paths for rule in config["dependency_paths"]):
        return labels | {"dependencies"}
    for text in (title, body):
        scores = {label: sum(term_matches(text, term) for term in terms) for label, terms in types.items()}
        best = max(scores, key=scores.get)
        if scores[best]:
            return labels | {best}
    return labels | {config["default_types"][kind]}
