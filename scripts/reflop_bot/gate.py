# SPDX-License-Identifier: Apache-2.0

_ASK = (
    "🔗 **If there is an issue for this pull request**, please link it through the Development sidebar "
    "or with a keyword such as `Closes #N` in the pull request description.\n\n"
    "📝 **If there isn't one**, please open an issue first so maintainers can discuss the change.\n\n"
)
_CLEARS = (
    "\n\nℹ️ This comment goes away on your next push or description edit once the issue is linked. See the "
    "[contribution guide](https://github.com/reflopai/reflop/blob/main/CONTRIBUTING.md#pull-requests)."
)
# For a PR that is or is about to be a draft.
LINK_NOTICE = (
    f"{_ASK}✅ This pull request stays a draft until then. Once the issue is linked, click **Ready for review** "
    f"at the bottom of the pull request.{_CLEARS}"
)
# The bot drafts a PR only once, so a PR marked ready before linking stays ready.
LINK_NOTICE_READY = f"{_ASK}✅ Please convert this pull request to a draft until the issue is linked.{_CLEARS}"


def check(api, number):
    for snapshot, issues in api.closing_issues(number):
        pull = snapshot
        if any(
            issue["state"] == "OPEN" and issue["repository"]["nameWithOwner"].lower() == api.repository.lower()
            for issue in issues
        ):
            return pull, True
    return pull, False


def needs_draft(pull, saw_draft):
    return not (saw_draft or pull["isDraft"] or pull["draftHistory"]["nodes"])


def enforce(api, pull, comments, saw_draft) -> tuple[bool, bool]:
    """Post or clear the issue-link notice.

    Return whether the PR is still open on the same base, and whether to request draft conversion.
    Only an unlinked PR is drafted; a linked PR keeps the state its author chose.
    """
    number = pull["number"]
    current, linked = check(api, number)
    if current["state"] != "OPEN" or current["baseRefName"] != pull["base"]["ref"]:
        return False, False
    draft = not linked and needs_draft(current, saw_draft)
    # The bot never closes a PR over a missing link; it only asks for one.
    if linked:
        notice = None
    elif draft or (current["isDraft"] and pull["draft"]):
        notice = LINK_NOTICE
    else:
        notice = LINK_NOTICE_READY
    api.reconcile_comment(number, comments, "gate", notice)
    return True, draft
