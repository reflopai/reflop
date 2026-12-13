# SPDX-License-Identifier: Apache-2.0
from .github import ApiError
from .paths import matches

FILE_LIMIT = 3000


def owned_paths(codeowners):
    paths = []
    for line in codeowners.splitlines():
        fields = line.partition("#")[0].split()
        if not fields:
            continue
        pattern, *owners = fields
        if not pattern.startswith("/") or any(char in pattern for char in "*?[]\\!") or not owners:
            raise ValueError("Watchdog expects anchored file or directory paths with code owners")
        paths.append(pattern[1:])
    if not paths:
        raise ValueError("CODEOWNERS has no security-sensitive paths")
    return paths


def changed_paths(files):
    # Review a rename across a security boundary in either direction.
    return {
        path for file in files
        for key in ("filename", "previous_filename")
        if (path := file.get(key))
    }


def needs_review(paths, owned, incomplete=False):
    return incomplete or any(matches(path, rule) for path in paths for rule in owned)


def revision(pull):
    return pull["head"]["sha"], pull["base"]["sha"], pull["base"]["ref"], pull["changed_files"]


def reconcile(api, pull, owned, config):
    number = pull["number"]
    files = list(api.pages(f"/pulls/{number}/files", limit=FILE_LIMIT))
    current = api.repo("GET", f"/pulls/{number}")
    if revision(pull) != revision(current):
        raise ApiError("Pull request changed during file inspection. Re-run repository bot if needed.")
    if current["state"] != "open":
        return current, set()

    paths = changed_paths(files)
    incomplete = len(files) != current["changed_files"]
    label = config["security_label"]
    labels = {item["name"] for item in current["labels"]}
    wanted = {label} if needs_review(paths, owned, incomplete) else set()
    api.update_labels(number, labels, wanted, config["new_labels"], managed={label})
    return current, paths
