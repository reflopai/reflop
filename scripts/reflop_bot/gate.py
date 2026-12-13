# SPDX-License-Identifier: Apache-2.0
from . import commands

LINK_REQUIRED = (
    "Link an open issue in this repository through the Development sidebar or with "
    "a closing keyword such as `Closes #123` in the description. Replace `123` with your issue number."
)


def check(api, number):
    linked = False
    for snapshot, issues in api.closing_issues(number):
        pull = snapshot
        if any(
            issue["state"] == "OPEN" and issue["repository"]["nameWithOwner"].lower() == api.repository.lower()
            for issue in issues
        ):
            linked = True
            break

    return pull, [] if linked else [LINK_REQUIRED]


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


def needs_draft(pull, saw_draft):
    return not (saw_draft or pull["isDraft"] or pull["draftHistory"]["nodes"])


def verify_close(api, number, before, saw_draft):
    current, problems = check(api, number)
    same_base = current["baseRefName"] == before["baseRefName"]
    unchanged = same_base and current["reopenHistory"] == before["reopenHistory"]
    closure = app_closure(api, current)
    if current["state"] != "OPEN" and (not closure or closure in before["latestClosure"]["nodes"]):
        return True, False
    if unchanged and problems:
        comments = api.pages(f"/issues/{number}/comments")
        if not has_allow(api, comments, closure["createdAt"] if closure else None):
            # An open read can lag the close. Keep the explanation in that case.
            return True, False
    if closure:
        reopen(api, number)
    else:
        clear_notice(api, number)
    return not same_base, same_base and not problems and needs_draft(current, saw_draft)


def enforce(api, pull, comments, saw_draft) -> tuple[bool, bool]:
    """Return whether to stop triage and whether to request draft conversion."""
    number = pull["number"]
    initial, problems = check(api, number)
    if initial["state"] != "OPEN" or initial["baseRefName"] != pull["base"]["ref"]:
        return True, False
    if not problems:
        api.reconcile_comment(number, comments, "gate", None)
        return False, needs_draft(initial, saw_draft)

    message = (
        f"{LINK_REQUIRED}\n\n"
        "After linking the issue, reopen the pull request if GitHub allows it. "
        "Otherwise, ask a maintainer to reopen it. "
        "See the [contribution guide](https://github.com/reflopai/reflop/blob/main/CONTRIBUTING.md#pull-requests)."
    )
    api.reconcile_comment(number, comments, "gate", message)

    before, pending = check(api, number)
    same_opening = (
        before["state"] == "OPEN"
        and before["baseRefName"] == initial["baseRefName"]
        and before["reopenHistory"] == initial["reopenHistory"]
    )
    if not same_opening or not pending:
        clear_notice(api, number)
        return not same_opening, same_opening and needs_draft(before, saw_draft)
    comments = list(api.pages(f"/issues/{number}/comments"))
    if has_allow(api, comments):
        api.reconcile_comment(number, comments, "gate", None)
        return False, False

    # GitHub does not support a conditional close. Reconcile even if the write
    # times out, since GitHub may already have applied it.
    try:
        api.repo("PATCH", f"/pulls/{number}", {"state": "closed"})
    finally:
        result = verify_close(api, number, before, saw_draft)
    return result
