# SPDX-License-Identifier: Apache-2.0

DRAFT_REQUIRED = "Start the pull request as a draft, or convert it to draft before reopening it."
LINK_REQUIRED = (
    "Link an open issue in this repository through the Development sidebar or with "
    "a closing keyword such as `Closes #123` in the description. Replace `123` with your issue number."
)


def violations(api, number, saw_draft, opened_ready):
    linked = False
    reopened = False
    for pull, issues in api.closing_issues(number):
        saw_draft |= pull["isDraft"] or any(
            node["__typename"] == "ReadyForReviewEvent" for node in pull["timelineItems"]["nodes"]
        )
        reopened |= bool(pull["reopenHistory"]["nodes"])
        if any(
            issue["state"] == "OPEN" and issue["repository"]["nameWithOwner"].lower() == api.repository.lower()
            for issue in issues
        ):
            linked = True
            break
    draft_required = not saw_draft or (opened_ready and not reopened)
    return [message for failed, message in ((draft_required, DRAFT_REQUIRED), (not linked, LINK_REQUIRED)) if failed]


def enforce(api, pull, comments, saw_draft, opened_ready=False):
    number = pull["number"]
    problems = violations(api, number, saw_draft, opened_ready)
    if not problems:
        api.reconcile_comment(number, comments, "gate", None)
        return False

    # Recheck before a destructive action. The description or a manual link may
    # have been fixed while this job was running.
    current = api.repo("GET", f"/pulls/{number}")
    if current["state"] != "open" or current["base"]["ref"] != pull["base"]["ref"]:
        return True
    problems = violations(api, number, saw_draft or current["draft"], opened_ready)
    if not problems:
        api.reconcile_comment(number, comments, "gate", None)
        return False

    instructions = "\n".join(f"- {problem}" for problem in problems)
    message = (
        f"This pull request needs the following changes before it can stay open.\n\n{instructions}\n\n"
        "After making the changes, reopen the pull request if GitHub allows it. "
        "Otherwise, ask a maintainer to reopen it. "
        "See the [contribution guide](https://github.com/reflopai/reflop/blob/main/CONTRIBUTING.md#pull-requests)."
    )
    api.reconcile_comment(number, comments, "gate", message)
    api.repo("PATCH", f"/pulls/{number}", {"state": "closed"})
    return True
