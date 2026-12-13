# SPDX-License-Identifier: Apache-2.0

DRAFT_REQUIRED = "Start the pull request as a draft, or convert it to draft before reopening it."
LINK_REQUIRED = (
    "Link an open issue in this repository through the Development sidebar or with "
    "a closing keyword such as `Closes #123` in the description. Replace `123` with your issue number."
)


def check(api, number, saw_draft, opened_ready):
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
    problems = [message for failed, message in ((draft_required, DRAFT_REQUIRED), (not linked, LINK_REQUIRED)) if failed]
    return pull, problems


def clear_notice(api, number):
    comments = list(api.pages(f"/issues/{number}/comments"))
    api.reconcile_comment(number, comments, "gate", None)


def verify_close(api, number, before, saw_draft, opened_ready):
    current, problems = check(api, number, saw_draft, opened_ready)
    same_base = current["baseRefName"] == before["baseRefName"]
    unchanged = same_base and current["reopenHistory"] == before["reopenHistory"]
    if current["state"] == "OPEN":
        if unchanged and problems:
            # This read can lag the close. Keep the explanation in that case.
            return True
        clear_notice(api, number)
        return not same_base

    if current["state"] == "CLOSED" and not (unchanged and problems):
        for closure in current["latestClosure"]["nodes"]:
            if (
                closure not in before["latestClosure"]["nodes"]
                and closure["createdAt"] == current["closedAt"]
                and (closure.get("actor") or {}).get("login") == api.bot_login
            ):
                api.repo("PATCH", f"/pulls/{number}", {"state": "open"})
                clear_notice(api, number)
                return not same_base
    return True


def enforce(api, pull, comments, saw_draft, opened_ready=False):
    number = pull["number"]
    initial, problems = check(api, number, saw_draft, opened_ready)
    if initial["state"] != "OPEN" or initial["baseRefName"] != pull["base"]["ref"]:
        return True
    if not problems:
        api.reconcile_comment(number, comments, "gate", None)
        return False

    while True:
        instructions = "\n".join(f"- {problem}" for problem in problems)
        message = (
            f"This pull request needs the following changes before it can stay open.\n\n{instructions}\n\n"
            "After making the changes, reopen the pull request if GitHub allows it. "
            "Otherwise, ask a maintainer to reopen it. "
            "See the [contribution guide](https://github.com/reflopai/reflop/blob/main/CONTRIBUTING.md#pull-requests)."
        )
        api.reconcile_comment(number, comments, "gate", message)

        before, pending = check(api, number, saw_draft, opened_ready)
        same_opening = (
            before["state"] == "OPEN"
            and before["baseRefName"] == initial["baseRefName"]
            and before["reopenHistory"] == initial["reopenHistory"]
        )
        if not same_opening or not pending:
            clear_notice(api, number)
            return not same_opening
        if pending == problems:
            break
        comments = list(api.pages(f"/issues/{number}/comments"))
        problems = pending

    # GitHub does not support a conditional close. Reconcile even if the write
    # times out, since GitHub may already have applied it.
    try:
        api.repo("PATCH", f"/pulls/{number}", {"state": "closed"})
    finally:
        closed = verify_close(api, number, before, saw_draft, opened_ready)
    return closed
