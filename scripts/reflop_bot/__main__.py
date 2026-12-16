# SPDX-License-Identifier: Apache-2.0
import json
import os
from functools import cache
from pathlib import Path

from . import commands, disclosure, duplicates, gate, labeler, review, watchdog
from .github import ApiError, GitHub

ITEM_EVENTS = {
    "issues": {"opened", "edited", "reopened"},
    "pull_request_target": {"opened", "edited", "reopened", "synchronize", "ready_for_review", "converted_to_draft"},
}
TRUSTED_AUTHORS = {"admin", "maintain", "write"}
ROOT = Path(__file__).resolve().parents[2]


def process(api, event_name, event, config, owned):
    if event["repository"]["full_name"].lower() != config["repository"].lower():
        return
    action = event["action"]
    sender = event.get("sender") or {}
    if sender.get("login") == api.bot_login:
        return

    @cache
    def role(login):
        return api.role(login)

    def user_role(user):
        return commands.user_role(user, role)

    command = None
    if event_name == "issue_comment":
        command = commands.parse(event["comment"].get("body") or "")
        if action != "created" or not command or user_role(sender) not in commands.MAINTAINERS:
            return
        subject = event["issue"]
        kind = "pull" if "pull_request" in subject else "issue"
    else:
        if action not in ITEM_EVENTS.get(event_name, ()):
            return
        kind = "pull" if event_name == "pull_request_target" else "issue"
        subject = event["pull_request" if kind == "pull" else "issue"]

    number = subject["number"]
    if type(number) is not int or number < 1:
        raise ValueError("Invalid issue or pull request number")

    item = api.repo("GET", f"/{'pulls' if kind == 'pull' else 'issues'}/{number}")
    if item["state"] != "open":
        return
    paths = set()
    if kind == "pull":
        if item["base"]["ref"] != config["base_branch"]:
            return
        item, paths = watchdog.reconcile(api, item, owned, config)
        if item["state"] != "open":
            return

    author_role = user_role(item.get("user"))
    external = author_role is not None and author_role not in TRUSTED_AUTHORS
    comments = list(api.pages(f"/issues/{number}/comments"))
    overrides = commands.active_overrides(comments, user_role)
    if kind == "pull" and external and "skip-labels" not in overrides:
        labels = {label["name"] for label in item["labels"]}
        api.update_labels(number, labels, labeler.classify(item, paths, config), config["new_labels"])

    ignore_duplicates = "ignore-duplicates" in overrides
    if ignore_duplicates:
        api.reconcile_comment(number, comments, "duplicates", None)

    eligible = True
    draft = False
    if kind == "pull" and external:
        if "allow" in overrides:
            api.reconcile_comment(number, comments, "gate", None)
        else:
            saw_draft = item["draft"] or (
                event_name == "pull_request_target"
                and (action == "ready_for_review" or subject.get("draft") is True)
            )
            eligible, draft = gate.enforce(api, item, comments, saw_draft)

    if kind == "pull" and eligible:
        disclose(api, item, comments, config, external)

    # Synchronizing changes files but not the duplicate search text.
    # Skip a PR the gate found closed or retargeted since this run read it.
    if eligible and not ignore_duplicates and action in {"opened", "edited", "reopened", "created"}:
        duplicates.reconcile(api, item, comments, config["duplicates"], kind)
    return number if draft else None


def disclose(api, pull, comments, config, external):
    """Label a PR whose description says AI tools were used; ask an external
    author who has not answered the AI Usage section to answer it. Authors
    listed in ai_exempt_authors are skipped entirely."""
    author = (pull.get("user") or {}).get("login", "")
    if author.lower() in {login.lower() for login in config["ai_exempt_authors"]}:
        return
    answer = disclosure.answer(pull.get("body"))
    label = config["ai_label"]
    labels = {item["name"] for item in pull["labels"]}
    wanted = answer == disclosure.USED
    if wanted != (label in labels):
        api.update_labels(pull["number"], labels, {label} if wanted else set(), config["new_labels"], managed={label})
    if external:
        api.reconcile_comment(pull["number"], comments, "ai-usage", None if answer else disclosure.NOTICE)


def main():
    config = json.loads((ROOT / ".github/repository-bot.json").read_text())
    if os.environ["GITHUB_REPOSITORY"].lower() != config["repository"].lower():
        return
    owned = watchdog.owned_paths((ROOT / ".github/CODEOWNERS").read_text())
    event = json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_text())
    api = GitHub(config["repository"], os.environ["REFLOP_BOT_TOKEN"], os.environ["REFLOP_BOT_SLUG"])
    event_name = os.environ["GITHUB_EVENT_NAME"]
    try:
        if os.environ.get("REFLOP_BOT_JOB") == "review-label":
            review.process(api, event_name, event, config)
        else:
            draft_pr = process(api, event_name, event, config, owned)
            if draft_pr is not None:
                with Path(os.environ["GITHUB_OUTPUT"]).open("a") as output:
                    output.write(f"draft_pr={draft_pr}\n")
    except ApiError as error:
        raise SystemExit(str(error)) from None


if __name__ == "__main__":
    main()
