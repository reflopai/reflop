# SPDX-License-Identifier: Apache-2.0

LINK_NOTICE = (
    "🔗 **If there is an issue for this pull request**, please link it through the Development sidebar "
    "or with a keyword such as `Closes #N`.\n\n"
    "📝 **If there isn't one**, please open an issue first so maintainers can discuss the change.\n\n"
    "✅ This pull request stays a draft until then. Once the issue is linked, click **Ready for review** "
    "at the bottom of the pull request.\n\n"
    "ℹ️ This comment goes away on your next push or description edit once the issue is linked. See the "
    "[contribution guide](https://github.com/reflopai/reflop/blob/main/CONTRIBUTING.md#pull-requests)."
)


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
    # The bot never closes a PR over a missing link; it only asks for one.
    api.reconcile_comment(number, comments, "gate", None if linked else LINK_NOTICE)
    return True, not linked and needs_draft(current, saw_draft)
