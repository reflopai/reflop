# SPDX-License-Identifier: Apache-2.0
from . import gate
from .github import ApiError

CI_WORKFLOW = ".github/workflows/ci.yml"
REVIEW_MARKER = "<!-- reflop-bot:coderabbit-ci -->"


def process(api, event_name, event, config):
    if event["repository"]["full_name"].lower() != config["repository"].lower():
        return
    if event_name == "workflow_run" and event["action"] == "in_progress":
        after_ci_starts(api, event["workflow_run"], config)
    elif event_name == "pull_request_target" and event["action"] == "synchronize":
        after_push(api, event["pull_request"], config)


def approval_message(sha):
    return f"GitHub started CI for `{sha[:7]}`.\n<!-- CI head {sha} -->"


def approved_for(api, comments, sha):
    # Comments written before the visible line was added hold only the hidden head.
    bodies = {f"{REVIEW_MARKER}\n{message}" for message in (approval_message(sha), f"<!-- CI head {sha} -->")}
    return any(api.is_bot_comment(comment) and comment.get("body") in bodies for comment in comments)


def clear_linked_notice(api, number, comments):
    # A link added through the Development sidebar fires no PR event, so CI
    # start is the next chance to see it. Only remove the notice here; the
    # triage job decides whether to post it and which wording to use.
    marker = "<!-- reflop-bot:gate -->\n"
    if any(api.is_bot_comment(comment) and (comment.get("body") or "").startswith(marker) for comment in comments):
        _, linked = gate.check(api, number)
        if linked:
            api.reconcile_comment(number, comments, "gate", None)


def clear_stale_approval(api, pull, comments, config):
    label = config["coderabbit_label"]
    labels = {item["name"] for item in pull["labels"]}
    if label in labels and not approved_for(api, comments, pull["head"]["sha"]):
        api.update_labels(pull["number"], labels, set(), config["new_labels"], managed={label})


def after_push(api, event_pull, config):
    number = event_pull["number"]
    if type(number) is not int or number < 1:
        raise ValueError("Invalid pull request number")
    current = api.repo("GET", f"/pulls/{number}")
    event_head = event_pull["head"]
    current_head = current["head"]
    if (
        current["state"] != "open"
        or current["base"]["ref"] != config["base_branch"]
        or not event_head.get("repo")
        or not current_head.get("repo")
        or event_head["repo"]["id"] != current_head["repo"]["id"]
        or event_head["ref"] != current_head["ref"]
        or config["coderabbit_label"] not in {item["name"] for item in current["labels"]}
    ):
        return
    comments = list(api.pages(f"/issues/{number}/comments"))
    clear_stale_approval(api, current, comments, config)


def matches_run(pull, run, base):
    head = pull["head"]
    repository = head.get("repo")
    return (
        pull["state"] == "open"
        and pull["base"]["ref"] == base
        and repository is not None
        and repository["id"] == run["head_repository"]["id"]
        and head["ref"] == run["head_branch"]
        and head["sha"] == run["head_sha"]
    )


def after_ci_starts(api, run, config):
    repository = run.get("head_repository")
    if (
        run["path"] != CI_WORKFLOW
        or run["event"] != "pull_request"
        or run["status"] != "in_progress"
        or not repository
        or not run["head_branch"]
    ):
        return

    base = config["base_branch"]
    head = f"{repository['owner']['login']}:{run['head_branch']}"
    for pull in api.pages("/pulls", state="open", head=head, base=base):
        if not matches_run(pull, run, base):
            continue

        number = pull["number"]
        comments = list(api.pages(f"/issues/{number}/comments"))
        try:
            clear_linked_notice(api, number, comments)
        except ApiError as error:
            # The cleanup is cosmetic; it must not block the review label.
            print(f"Could not refresh the issue-link comment on PR #{number}: {error}")
        labeled_head = approved_for(api, comments, run["head_sha"])
        label = config["coderabbit_label"]
        if not labeled_head:
            clear_stale_approval(api, pull, comments, config)
        # Also rewrites an approval for this head that still uses the old format.
        api.reconcile_comment(number, comments, "coderabbit-ci", approval_message(run["head_sha"]))

        # The author may have pushed since CI started or while recording the
        # approval. Only send the label when the approved head is still current.
        current = api.repo("GET", f"/pulls/{number}")
        labels = {item["name"] for item in current["labels"]}
        if not matches_run(current, run, base) or label in labels:
            continue
        api.update_labels(number, labels, {label}, config["new_labels"])
        # GitHub does not condition label writes on the PR head.
        latest = api.repo("GET", f"/pulls/{number}")
        if not matches_run(latest, run, base):
            labels = {item["name"] for item in latest["labels"]}
            api.update_labels(number, labels, set(), config["new_labels"], managed={label})
