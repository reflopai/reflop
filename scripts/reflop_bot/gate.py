# SPDX-License-Identifier: Apache-2.0
from . import commands

DRAFT_REQUIRED = "Start the pull request as a draft, or convert it to draft before reopening it."
LINK_REQUIRED = (
    "Link an open issue in this repository through the Development sidebar or with "
    "a closing keyword such as `Closes #123` in the description. Replace `123` with your issue number."
)


def check(api, number, saw_draft, opened_ready):
    linked = False
    for snapshot, issues in api.closing_issues(number):
        pull = snapshot
        if any(
            issue["state"] == "OPEN" and issue["repository"]["nameWithOwner"].lower() == api.repository.lower()
            for issue in issues
        ):
            linked = True
            break

    transitions = pull["draftHistory"]["nodes"]
    reopens = pull["reopenHistory"]["nodes"]
    if transitions and transitions[0]["__typename"] == "ConvertToDraftEvent":
        # Converting to draft was the first transition, so it opened ready.
        draft_required = not reopens or reopens[0]["createdAt"] < transitions[0]["createdAt"]
    else:
        draft_required = not (saw_draft or pull["isDraft"] or transitions) or (opened_ready and not reopens)

    problems = [message for failed, message in ((draft_required, DRAFT_REQUIRED), (not linked, LINK_REQUIRED)) if failed]
    return pull, problems


def clear_notice(api, number):
    comments = list(api.pages(f"/issues/{number}/comments"))
    api.reconcile_comment(number, comments, "gate", None)


def has_allow(api, comments, closed_at=None):
    for comment in comments:
        if commands.parse(comment.get("body") or "") != "allow":
            continue
        updated_at = comment.get("updated_at")
        if closed_at is not None and (updated_at is None or updated_at > closed_at):
            continue
        if commands.user_role(comment.get("user"), api.role) in commands.MAINTAINERS:
            return True
    return False


def app_closure(api, pull):
    closure = next(iter(pull["latestClosure"]["nodes"]), None)
    if (
        pull["state"] == "CLOSED"
        and closure
        and closure["createdAt"] == pull["closedAt"]
        and (closure.get("actor") or {}).get("login") == api.bot_login
    ):
        return closure
    return None


def reopen(api, number):
    api.repo("PATCH", f"/pulls/{number}", {"state": "open"})
    clear_notice(api, number)


def recover_allow(api, pull, comment_id) -> bool:
    number = pull["number"]
    current, _ = next(api.closing_issues(number))
    closure = app_closure(api, current)
    if not closure or current["baseRefName"] != pull["base"]["ref"]:
        return False
    comments = list(api.pages(f"/issues/{number}/comments"))
    command = (comment for comment in comments if comment["id"] == comment_id)
    if not has_allow(api, command, closure["createdAt"]):
        return False
    reopen(api, number)
    return True


def verify_close(api, number, before, saw_draft, opened_ready):
    current, problems = check(api, number, saw_draft, opened_ready)
    same_base = current["baseRefName"] == before["baseRefName"]
    unchanged = same_base and current["reopenHistory"] == before["reopenHistory"]
    closure = app_closure(api, current)
    if current["state"] != "OPEN" and (not closure or closure in before["latestClosure"]["nodes"]):
        return True
    if unchanged and problems:
        comments = api.pages(f"/issues/{number}/comments")
        if not has_allow(api, comments, closure["createdAt"] if closure else None):
            # An open read can lag the close. Keep the explanation in that case.
            return True
    if closure:
        reopen(api, number)
    else:
        clear_notice(api, number)
    return not same_base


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
        comments = list(api.pages(f"/issues/{number}/comments"))
        if has_allow(api, comments):
            api.reconcile_comment(number, comments, "gate", None)
            return False
        if pending == problems:
            break
        problems = pending

    # GitHub does not support a conditional close. Reconcile even if the write
    # times out, since GitHub may already have applied it.
    try:
        api.repo("PATCH", f"/pulls/{number}", {"state": "closed"})
    finally:
        closed = verify_close(api, number, before, saw_draft, opened_ready)
    return closed
