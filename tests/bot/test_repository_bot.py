# SPDX-License-Identifier: Apache-2.0
import json
import time
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import Mock, call, patch
from urllib.request import HTTPRedirectHandler

from scripts.reflop_bot import commands, disclosure, duplicates, gate, labeler, review, watchdog
from scripts.reflop_bot.__main__ import process
from scripts.reflop_bot.github import ApiError, GitHub

ROOT = Path(__file__).resolve().parents[2]
CONFIG = json.loads((ROOT / ".github/repository-bot.json").read_text())
OWNED = watchdog.owned_paths((ROOT / ".github/CODEOWNERS").read_text())
REPO = CONFIG["repository"]
CONTRIBUTOR = {"login": "guest", "type": "User"}
MAINTAINER = {"login": "maintainer", "type": "User"}
BOT = {"login": "reflop[bot]", "type": "Bot"}
TEMPLATE = (ROOT / ".github/PULL_REQUEST_TEMPLATE.md").read_text()
NO_AI = TEMPLATE
USED_AI = TEMPLATE.replace("- [ ] AI tools", "- [x] AI tools") + "\nCodex drafted the tests; I reviewed them.\n"


def entry(title="Worker crashes in sandbox", body="", **fields):
    return {"number": 9, "title": title, "body": body, "labels": [], "user": CONTRIBUTOR, "state": "open"} | fields


def pull(**fields):
    return entry(draft=True, head={"sha": "one"}, base={"sha": "base", "ref": "main"}, changed_files=1) | fields


def issue_link(repository=REPO, state="OPEN"):
    return {"state": state, "repository": {"nameWithOwner": repository}}


def history(*links, draft=True, was_ready=False, converted=False, base="main", state="OPEN"):
    nodes = [{"__typename": "ReadyForReviewEvent"}] if was_ready else []
    if converted:
        nodes = [{"__typename": "ConvertToDraftEvent"}]
    return {"state": state, "baseRefName": base, "isDraft": draft, "draftHistory": {"nodes": nodes}}, list(links)


def writes(api):
    return [item for item in api.repo.call_args_list if item.args[0] != "GET"]


def event(action, *, pr=None, issue=None, sender=CONTRIBUTOR, body=""):
    return {
        "action": action,
        "repository": {"full_name": REPO},
        "sender": sender,
        "pull_request": pr,
        "issue": issue,
        "comment": {"body": body},
    }


class RepositoryBotTests(unittest.TestCase):
    def api(self, item, files=(), comments=(), role="read", links=None):
        api = Mock(spec=GitHub)
        api.repository = REPO
        api.bot_login = BOT["login"]

        def closing_issues(number):
            return iter([history(issue_link())] if links is None else links)

        api.role.side_effect = lambda login: "maintain" if login == MAINTAINER["login"] else role
        api.repo.side_effect = lambda method, path, data=None: deepcopy(item)
        api.pages.side_effect = lambda path, **kwargs: iter(
            files if path.endswith("/files") else comments if path.endswith("/comments") else []
        )
        api.closing_issues.side_effect = closing_issues
        return api

    def test_external_issue_gets_no_keyword_labels(self):
        issue = entry("Worker crashes in sandbox", "reflopd reports an error in the kernel")
        api = self.api(issue)
        with patch.object(duplicates, "reconcile") as advise:
            process(api, "issues", event("opened", issue=issue), CONFIG, OWNED)
            advise.assert_called_once()
        api.update_labels.assert_not_called()
        self.assertEqual(writes(api), [])

    def test_unlinked_pr_stays_open_with_a_notice_and_keeps_security_flag(self):
        pr = pull(draft=False)
        api = self.api(pr, [{"filename": "server/worker/reflop_worker/validate.py"}], links=[
            history(issue_link("fork/reflop"), issue_link(state="CLOSED"), draft=False),
        ])
        draft_pr = process(api, "pull_request_target", event("opened", pr=pr), CONFIG, OWNED)
        self.assertEqual(api.update_labels.call_args_list[0].args[2], {"security review"})
        api.reconcile_comment.assert_any_call(9, [], "gate", gate.LINK_NOTICE)
        # An unlinked PR that opened as ready is drafted like a linked one.
        self.assertEqual(draft_pr, 9)
        self.assertEqual(writes(api), [])
        api.closing_issues.assert_called_once_with(9)

    def test_link_notice_asks_for_an_issue_and_never_closes(self):
        self.assertEqual(gate.LINK_NOTICE.split("\n\n"), [
            "🔗 **If there is an issue for this pull request**, please link it through the Development sidebar "
            "or with a keyword such as `Closes #N` in the pull request description.",
            "📝 **If there isn't one**, please open an issue first so maintainers can discuss the change.",
            "✅ This pull request stays a draft until then. Once the issue is linked, click **Ready for review** "
            "at the bottom of the pull request.",
            "ℹ️ This comment goes away on your next push or description edit once the issue is linked. See the "
            "[contribution guide](https://github.com/reflopai/reflop/blob/main/CONTRIBUTING.md#pull-requests).",
        ])
        pr = pull()
        for action in ("opened", "edited", "reopened", "synchronize", "ready_for_review", "converted_to_draft"):
            with self.subTest(action=action):
                api = self.api(pr, [{"filename": "README.md"}], links=[history()])
                process(api, "pull_request_target", event(action, pr=pr), CONFIG, OWNED)
                api.reconcile_comment.assert_any_call(9, [], "gate", gate.LINK_NOTICE)
                self.assertEqual(writes(api), [])

    def test_a_new_link_clears_the_notice(self):
        pr = pull()
        notice = {"body": f"<!-- reflop-bot:gate -->\n{gate.LINK_NOTICE}", "user": BOT}
        api = self.api(pr, [{"filename": "README.md"}], comments=[notice], links=[history(issue_link())])
        process(api, "pull_request_target", event("edited", pr=pr), CONFIG, OWNED)
        api.reconcile_comment.assert_any_call(9, [notice], "gate", None)
        self.assertEqual(writes(api), [])

    def test_gate_skips_a_pr_closed_or_retargeted_since_the_event(self):
        for snapshot in (history(state="CLOSED"), history(base="other")):
            with self.subTest(snapshot=snapshot[0]):
                api = self.api(pull())
                api.closing_issues.side_effect = [iter([snapshot])]
                self.assertEqual(gate.enforce(api, pull(), [], False), (False, False))
                api.reconcile_comment.assert_not_called()
                api.repo.assert_not_called()

                pr = pull(draft=False)
                api = self.api(pr, [{"filename": "README.md"}], links=[snapshot])
                with patch.object(duplicates, "reconcile") as advise:
                    draft_pr = process(api, "pull_request_target", event("opened", pr=pr), CONFIG, OWNED)
                    advise.assert_not_called()
                self.assertIsNone(draft_pr)
                api.reconcile_comment.assert_not_called()

    def test_eligible_open_prs_keep_duplicate_suggestions(self):
        for links in ([history(issue_link())], [history()]):
            with self.subTest(linked=bool(links[0][1])):
                pr = pull()
                api = self.api(pr, [{"filename": "README.md"}], links=links)
                with patch.object(duplicates, "reconcile") as advise:
                    process(api, "pull_request_target", event("opened", pr=pr), CONFIG, OWNED)
                    advise.assert_called_once_with(api, pr, [], CONFIG["duplicates"], "pull")

    def test_ready_pr_can_prove_prior_draft_and_link_later_in_connection(self):
        pr = pull(title="Clarify the README", draft=False)
        api = self.api(pr, [{"filename": "README.md"}], links=[
            history(issue_link("fork/reflop"), draft=False, was_ready=True),
            history(issue_link(), draft=False, was_ready=True),
        ])
        process(api, "pull_request_target", event("edited", pr=pr), CONFIG, OWNED)
        self.assertTrue(all(call.args[0] == "GET" for call in api.repo.call_args_list))
        self.assertEqual(api.update_labels.call_args_list[1].args[2], {"documentation"})

    def test_ready_event_supplies_draft_evidence_before_timeline_catches_up(self):
        pr = pull(draft=False)
        api = self.api(pr, [{"filename": "README.md"}], links=[history(draft=False)])
        draft_pr = process(api, "pull_request_target", event("ready_for_review", pr=pr), CONFIG, OWNED)
        self.assertTrue(all(call.args[0] == "GET" for call in api.repo.call_args_list))
        self.assertIsNone(draft_pr)

    def test_only_an_unlinked_ready_pr_is_drafted(self):
        pr = pull(draft=False)
        for action in ("opened", "edited"):
            for linked in (True, False):
                with self.subTest(action=action, linked=linked):
                    links = [history(issue_link(), draft=False) if linked else history(draft=False)]
                    api = self.api(pr, [{"filename": "README.md"}], links=links)
                    draft_pr = process(api, "pull_request_target", event(action, pr=pr), CONFIG, OWNED)
                    self.assertEqual(draft_pr, None if linked else 9)
                    api.reconcile_comment.assert_any_call(9, [], "gate", None if linked else gate.LINK_NOTICE)
                    self.assertEqual(writes(api), [])

    def test_notice_matches_whether_the_unlinked_pr_is_or_will_be_a_draft(self):
        self.assertIn("✅ Please convert this pull request to a draft until the issue is linked.",
                      gate.LINK_NOTICE_READY.split("\n\n"))
        self.assertEqual(gate.LINK_NOTICE.split("\n\n")[::3], gate.LINK_NOTICE_READY.split("\n\n")[::3])
        cases = {
            # (REST draft, GraphQL snapshot, event): notice
            "opened ready, about to be drafted": (False, history(draft=False), "opened", gate.LINK_NOTICE),
            "already a draft": (True, history(draft=True, converted=True), "synchronize", gate.LINK_NOTICE),
            "marked ready before linking": (False, history(draft=False, was_ready=True), "ready_for_review",
                                            gate.LINK_NOTICE_READY),
            "ready, timeline not caught up": (False, history(draft=True, converted=True), "ready_for_review",
                                              gate.LINK_NOTICE_READY),
            "drafted again by the author": (True, history(draft=True, was_ready=True), "converted_to_draft",
                                            gate.LINK_NOTICE),
        }
        for name, (rest_draft, snapshot, action, notice) in cases.items():
            with self.subTest(name):
                pr = pull(draft=rest_draft)
                api = self.api(pr, [{"filename": "README.md"}], links=[snapshot])
                process(api, "pull_request_target", event(action, pr=pr), CONFIG, OWNED)
                api.reconcile_comment.assert_any_call(9, [], "gate", notice)
                self.assertEqual(writes(api), [])

    def test_unlinked_pr_with_a_prior_draft_does_not_get_converted_again(self):
        pr = pull(draft=False)
        links = [history(draft=False, converted=True)]
        api = self.api(pr, [{"filename": "README.md"}], links=links)
        draft_pr = process(api, "pull_request_target", event("opened", pr=pr), CONFIG, OWNED)
        self.assertIsNone(draft_pr)
        self.assertTrue(all(call.args[0] == "GET" for call in api.repo.call_args_list))

    def test_maintainer_allow_removes_the_notice_and_skips_drafting(self):
        pr = pull(draft=False)
        allow = {"id": 17, "body": "/reflop-bot allow", "user": MAINTAINER}
        api = self.api(pr, [{"filename": "README.md"}], comments=[allow], links=[history(draft=False)])
        draft_pr = process(api, "pull_request_target", event("opened", pr=pr), CONFIG, OWNED)
        self.assertIsNone(draft_pr)
        api.closing_issues.assert_not_called()
        api.reconcile_comment.assert_any_call(9, [allow], "gate", None)
        self.assertEqual(writes(api), [])

    def test_allow_on_a_closed_pr_does_not_reopen_it(self):
        pr = pull(state="closed")
        issue = {"number": pr["number"], "state": "open", "pull_request": {}}
        allow = {"id": 17, "body": "/reflop-bot allow", "user": MAINTAINER}
        queued = event("created", issue=issue, sender=MAINTAINER) | {"comment": allow}
        api = self.api(pr, [{"filename": "README.md"}], comments=[allow])
        process(api, "issue_comment", queued, CONFIG, OWNED)
        self.assertEqual(writes(api), [])
        api.reconcile_comment.assert_not_called()

    def test_api_errors_never_close_pr(self):
        pr = pull()
        api = self.api(pr, [{"filename": "README.md"}])
        api.closing_issues.side_effect = ApiError("cannot verify")
        with self.assertRaises(ApiError):
            process(api, "pull_request_target", event("opened", pr=pr), CONFIG, OWNED)
        self.assertTrue(all(call.args[0] == "GET" for call in api.repo.call_args_list))

    def test_missing_permission_does_not_close_or_classify(self):
        pr = pull(draft=False)
        api = self.api(pr, [{"filename": "README.md"}], role=None)
        process(api, "pull_request_target", event("opened", pr=pr), CONFIG, OWNED)
        api.closing_issues.assert_not_called()
        api.update_labels.assert_called_once()  # Watchdog only.

    def test_write_access_exempts_contribution_gate_but_not_watchdog(self):
        pr = pull(draft=False)
        api = self.api(pr, [{"filename": "notes.md", "previous_filename": "pkg/wire/wire.go"}], role="write")
        process(api, "pull_request_target", event("opened", pr=pr), CONFIG, OWNED)
        api.closing_issues.assert_not_called()
        self.assertEqual(api.update_labels.call_args.args[2], {"security review"})

    def test_duplicate_suggestions_apply_to_maintainer_issues(self):
        issue = entry(user=MAINTAINER)
        api = self.api(issue)
        with patch.object(duplicates, "reconcile") as report:
            process(api, "issues", event("opened", issue=issue, sender=MAINTAINER), CONFIG, OWNED)
            report.assert_called_once_with(api, issue, [], CONFIG["duplicates"], "issue")
        api.update_labels.assert_not_called()

    def test_bot_authored_pr_still_gets_security_label(self):
        pr = pull(user={"login": "dependabot[bot]", "type": "Bot"})
        api = self.api(pr, [{"filename": "go.mod"}])
        process(api, "pull_request_target", event("opened", pr=pr, sender=pr["user"]), CONFIG, OWNED)
        self.assertEqual(api.update_labels.call_args.args[2], {"security review"})
        api.role.assert_not_called()

    def test_other_base_or_repository_does_not_process(self):
        pr = pull(base={"sha": "base", "ref": "feature"})
        api = self.api(pr)
        process(api, "pull_request_target", event("edited", pr=pr), CONFIG, OWNED)
        api.pages.assert_not_called()
        foreign = event("edited", pr=pr) | {"repository": {"full_name": "fork/reflop"}}
        api.reset_mock()
        process(api, "pull_request_target", foreign, CONFIG, OWNED)
        api.repo.assert_not_called()

    def test_races_or_uninspected_files_do_not_clear_security_label(self):
        pr = pull(changed_files=3001)
        api = self.api(pr, [{"filename": "README.md"}])
        watchdog.reconcile(api, pr, OWNED, CONFIG)
        self.assertEqual(api.update_labels.call_args.args[2], {"security review"})
        api.update_labels.reset_mock()
        api.repo.side_effect = None
        api.repo.return_value = pr | {"head": {"sha": "two"}}
        with self.assertRaises(ApiError):
            watchdog.reconcile(api, pr, OWNED, CONFIG)
        api.update_labels.assert_not_called()

    def test_command_only_authorizes_current_maintainers(self):
        pr = pull(draft=False)
        fake = {"body": "/reflop-bot allow", "user": CONTRIBUTOR, "author_association": "OWNER"}
        api = self.api(pr, [{"filename": "README.md"}], comments=[fake], links=[history(draft=False)])
        process(api, "pull_request_target", event("opened", pr=pr), CONFIG, OWNED)
        api.reconcile_comment.assert_any_call(9, [fake], "gate", gate.LINK_NOTICE)

        override = fake | {"user": MAINTAINER}
        api = self.api(pr, [{"filename": "README.md"}], comments=[fake, override])
        process(api, "pull_request_target", event("reopened", pr=pr), CONFIG, OWNED)
        api.closing_issues.assert_not_called()
        self.assertTrue(all(call.args[0] == "GET" for call in api.repo.call_args_list))

        self.assertEqual(commands.active_overrides([override], lambda user: "write"), set())

    def test_only_maintainer_commands_trigger_comment_and_bot_events_are_ignored(self):
        pr = pull()
        api = self.api(pr)
        issue = {"number": pr["number"], "pull_request": {}}
        process(api, "issue_comment", event("created", issue=issue, body="/reflop-bot allow"), CONFIG, OWNED)
        process(api, "issue_comment", event("created", issue=issue, sender=BOT, body="/reflop-bot recheck"), CONFIG, OWNED)
        process(api, "pull_request_target", event("closed", pr=pr), CONFIG, OWNED)
        process(api, "pull_request_target", event("labeled", pr=pr), CONFIG, OWNED)
        api.repo.assert_not_called()

        process(api, "issue_comment", event("created", issue=issue, sender=MAINTAINER, body="/reflop-bot recheck"),
                CONFIG, OWNED)
        api.closing_issues.assert_called_once_with(pr["number"])

    def test_triage_overrides_leave_watchdog_and_gate_enabled(self):
        pr = pull()
        comments = [
            {"body": "/reflop-bot skip-labels", "user": MAINTAINER},
            {"body": "/reflop-bot ignore-duplicates", "user": MAINTAINER},
        ]
        api = self.api(pr, [{"filename": "proto/reflop/v1/graph.proto"}], comments=comments)
        process(api, "pull_request_target", event("opened", pr=pr), CONFIG, OWNED)
        api.update_labels.assert_called_once()
        self.assertEqual(api.update_labels.call_args.args[2], {"security review"})
        api.reconcile_comment.assert_any_call(pr["number"], comments, "duplicates", None)
        api.closing_issues.assert_called_once_with(pr["number"])

    def ci_approval(self):
        pr = pull(head={"sha": "approved", "ref": "topic", "repo": {"id": 25}})
        run = {
            "path": ".github/workflows/ci.yml",
            "event": "pull_request",
            "status": "in_progress",
            "head_repository": {"id": 25, "owner": {"login": "guest"}},
            "head_branch": "topic",
            "head_sha": "approved",
        }
        return pr, run

    def test_ci_start_labels_only_the_approved_current_pr_revision(self):
        pr, run = self.ci_approval()
        api = self.api(pr)
        api.pages.side_effect = lambda path, **params: iter([pr] if path == "/pulls" else [])
        review.process(api, "workflow_run", event("in_progress") | {"workflow_run": run}, CONFIG)
        api.pages.assert_any_call("/pulls", state="open", head="guest:topic", base="main")
        api.update_labels.assert_called_once_with(9, set(), {CONFIG["coderabbit_label"]}, CONFIG["new_labels"])

        api.reset_mock()
        api.repo.side_effect = None
        api.repo.return_value = pr | {"head": pr["head"] | {"sha": "new-push"}}
        review.after_ci_starts(api, run, CONFIG)
        api.update_labels.assert_not_called()

    def test_ci_start_clears_the_issue_notice_once_the_pr_is_linked(self):
        pr, run = self.ci_approval()
        notice = {"body": f"<!-- reflop-bot:gate -->\n{gate.LINK_NOTICE}", "user": BOT}
        forged = notice | {"user": CONTRIBUTOR}
        cases = {
            # (comments, links): whether the bot removes the notice
            "linked through the sidebar": ([notice], [history(issue_link())], True),
            "still unlinked": ([notice], [history()], False),
            "contributor's copy of the notice": ([forged], [history(issue_link())], False),
        }
        for name, (comments, links, cleared) in cases.items():
            with self.subTest(name):
                api = self.api(pr, links=links)
                api.is_bot_comment.side_effect = lambda comment: comment["user"] == BOT
                api.pages.side_effect = lambda path, comments=comments, **params: iter(
                    [pr] if path == "/pulls" else comments)
                review.after_ci_starts(api, run, CONFIG)
                gate_calls = [item for item in api.reconcile_comment.call_args_list if item.args[2] == "gate"]
                self.assertEqual(gate_calls, [call(9, comments, "gate", None)] if cleared else [])
                if name == "contributor's copy of the notice":
                    api.closing_issues.assert_not_called()
                # The CodeRabbit approval still proceeds.
                api.update_labels.assert_called_once_with(9, set(), {CONFIG["coderabbit_label"]}, CONFIG["new_labels"])

    def test_a_failed_notice_refresh_does_not_block_the_review_label(self):
        pr, run = self.ci_approval()
        notice = {"body": f"<!-- reflop-bot:gate -->\n{gate.LINK_NOTICE}", "user": BOT}
        api = self.api(pr)
        api.is_bot_comment.side_effect = lambda comment: comment["user"] == BOT
        api.pages.side_effect = lambda path, **params: iter([pr] if path == "/pulls" else [notice])
        api.closing_issues.side_effect = ApiError("GitHub could not verify pull request links")
        with patch("builtins.print") as log:
            review.after_ci_starts(api, run, CONFIG)
        log.assert_called_once()
        self.assertNotIn("gate", [item.args[2] for item in api.reconcile_comment.call_args_list])
        api.reconcile_comment.assert_any_call(9, [notice], "coderabbit-ci", review.approval_message("approved"))
        api.update_labels.assert_called_once_with(9, set(), {CONFIG["coderabbit_label"]}, CONFIG["new_labels"])

    def test_waiting_ci_and_other_workflows_do_not_trigger_review(self):
        pr, run = self.ci_approval()
        api = self.api(pr)
        review.process(api, "workflow_run", event("requested") | {"workflow_run": run}, CONFIG)
        for fields in ({"status": "waiting"}, {"path": ".github/workflows/other.yml"}, {"event": "push"}):
            review.after_ci_starts(api, run | fields, CONFIG)
        api.pages.assert_not_called()
        api.update_labels.assert_not_called()

    def test_ci_start_removes_label_if_a_push_overlaps_the_write(self):
        pr, run = self.ci_approval()
        label = CONFIG["coderabbit_label"]
        newer = pr | {"head": pr["head"] | {"sha": "new-push"}, "labels": [{"name": label}]}
        api = self.api(pr)
        api.pages.side_effect = lambda path, **params: iter([pr] if path == "/pulls" else [])
        api.repo.side_effect = [pr, newer]

        review.after_ci_starts(api, run, CONFIG)

        self.assertEqual(api.update_labels.call_args_list, [
            call(9, set(), {label}, CONFIG["new_labels"]),
            call(9, {label}, set(), CONFIG["new_labels"], managed={label}),
        ])

    def test_ci_start_refreshes_label_only_for_a_different_revision(self):
        pr, run = self.ci_approval()
        label = CONFIG["coderabbit_label"]
        pr["labels"] = [{"name": label}]
        api = self.api(pr)
        api.is_bot_comment.return_value = True
        recorded = {
            "approved, old format": "<!-- CI head approved -->",
            "approved, new format": review.approval_message("approved"),
            "old head, old format": "<!-- CI head old -->",
            "old head, new format": review.approval_message("old"),
        }
        for name, message in recorded.items():
            with self.subTest(recorded=name):
                api.reset_mock()
                comment = {"body": f"{review.REVIEW_MARKER}\n{message}", "user": BOT}
                api.pages.side_effect = lambda path, comment=comment, **params: iter([pr] if path == "/pulls" else [comment])
                approved = name.startswith("approved")
                # GitHub returns the new label set after the bot removes an old approval.
                api.repo.side_effect = None
                api.repo.return_value = pr if approved else pr | {"labels": []}
                review.after_ci_starts(api, run, CONFIG)
                # The comment is rewritten in the current format; GitHub skips an unchanged body.
                api.reconcile_comment.assert_called_once_with(
                    9, [comment], "coderabbit-ci", review.approval_message("approved"))
                if approved:
                    api.update_labels.assert_not_called()
                else:
                    self.assertEqual(api.update_labels.call_args_list, [
                        call(9, {label}, set(), CONFIG["new_labels"], managed={label}),
                        call(9, set(), {label}, CONFIG["new_labels"]),
                    ])

    def test_ci_approval_comment_shows_the_head_and_records_the_full_sha(self):
        sha = "ff7c0a7" + "0123456789abcdef0123456789abcdef0"
        self.assertEqual(review.approval_message(sha), f"GitHub started CI for `ff7c0a7`.\n<!-- CI head {sha} -->")

    def test_ci_approval_accepts_both_formats_from_the_bot_only(self):
        api = GitHub(REPO, "test-only-token", "reflop")
        sha = "ff7c0a7" + "0123456789abcdef0123456789abcdef0"
        old = f"{review.REVIEW_MARKER}\n<!-- CI head {sha} -->"
        new = f"{review.REVIEW_MARKER}\n{review.approval_message(sha)}"
        for body in (old, new):
            with self.subTest(body=body):
                self.assertTrue(review.approved_for(api, [{"body": body, "user": BOT}], sha))
                self.assertFalse(review.approved_for(api, [{"body": body, "user": CONTRIBUTOR}], sha))
                self.assertFalse(review.approved_for(api, [{"body": body, "user": BOT}], "1" * 40))
                self.assertFalse(review.approved_for(api, [{"body": body, "user": BOT}], sha[:7]))

    def test_ci_start_rewrites_an_old_format_approval_in_place(self):
        api = GitHub(REPO, "test-only-token", "reflop")
        sha = "ff7c0a7" + "0123456789abcdef0123456789abcdef0"
        old = {"id": 3, "body": f"{review.REVIEW_MARKER}\n<!-- CI head {sha} -->", "user": BOT}
        new_body = f"{review.REVIEW_MARKER}\n{review.approval_message(sha)}"
        with patch.object(api, "repo") as repo:
            api.reconcile_comment(9, [old], "coderabbit-ci", review.approval_message(sha))
            repo.assert_called_once_with("PATCH", "/issues/comments/3", {"body": new_body})
            repo.reset_mock()
            api.reconcile_comment(9, [old | {"body": new_body}], "coderabbit-ci", review.approval_message(sha))
            repo.assert_not_called()

    def test_push_cleanup_keeps_a_coderabbit_label_for_the_approved_head(self):
        label = CONFIG["coderabbit_label"]
        pr, run = self.ci_approval()
        pr["labels"] = [{"name": label}]
        cases = [(approved, message) for approved in (run["head_sha"], "old")
                 for message in (f"<!-- CI head {approved} -->", review.approval_message(approved))]
        for approved, message in cases:
            with self.subTest(approved=approved, message=message):
                comment = {"body": f"{review.REVIEW_MARKER}\n{message}", "user": BOT}
                api = self.api(pr, comments=[comment])
                api.is_bot_comment.return_value = True
                review.process(api, "pull_request_target", event("synchronize", pr=pr), CONFIG)
                if approved == run["head_sha"]:
                    api.update_labels.assert_not_called()
                else:
                    api.update_labels.assert_called_once_with(9, {label}, set(), CONFIG["new_labels"], managed={label})

    def test_labels_come_from_changed_paths_only(self):
        # Titles and descriptions full of component and type terms add nothing.
        wordy = entry("Fix reflopd worker crash in the client", "Add a protobuf test for this error")
        self.assertEqual(labeler.classify(wordy, set(), CONFIG), set())
        self.assertEqual(labeler.classify(wordy, {"server/worker/policy.py", "tests/bot/x.py"}, CONFIG),
                         {"area: worker", "area: testing"})
        self.assertEqual(labeler.classify(entry("Refresh"), {"go.sum"}, CONFIG), {"dependencies"})
        self.assertEqual(labeler.classify(entry("Typo"), {"docs/OPSET.md"}, CONFIG), {"documentation"})
        triaged = entry(labels=[{"name": "enhancement"}, {"name": "blocked"}])
        self.assertEqual(labeler.classify(triaged, {"docs/OPSET.md"}, CONFIG), set())
        self.assertNotIn("types", CONFIG)
        self.assertTrue(all(isinstance(prefixes, list) for prefixes in CONFIG["components"].values()))

    def test_watchdog_exact_paths_and_renames(self):
        paths = watchdog.changed_paths([{"filename": "docs/worker.md", "previous_filename": "server/worker/policy.py"}])
        self.assertTrue(watchdog.needs_review(paths, OWNED))
        self.assertTrue(watchdog.needs_review({".github/CODEOWNERS", "scripts/reflop_bot/commands/__init__.py"}, OWNED))
        self.assertFalse(watchdog.needs_review({"docs/worker.md", "install.sh.backup", "server-examples/foo"}, OWNED))
        with self.assertRaises(ValueError):
            watchdog.owned_paths("/server/* @owner")

    def test_duplicate_search_ranks_synonyms_filters_later_items_and_does_not_close(self):
        issue = entry("Quantized attention CUDA out of memory", number=20)
        api = self.api(issue)
        api.pages.side_effect = lambda path, **params: iter([
            entry("OOM with quantized attention", number=8),
            entry("Quantized attention CUDA out of memory", number=21),
            entry("Out of memory installing Python", number=7),
            entry("Sandbox rejects unknown devices", number=5),
        ])
        duplicates.reconcile(api, issue, [], CONFIG["duplicates"], "issue")
        api.repo.assert_not_called()
        note = api.reconcile_comment.call_args.args[3]
        self.assertIn("#8", note)
        self.assertNotIn("#21", note)
        self.assertNotIn("#7", note)

    def test_duplicate_suggestions_name_only_items_of_the_same_kind(self):
        # PR #310 linked issue #271, and the bot still suggested #271 as a
        # duplicate of the PR. An external PR must link an issue, so a PR is
        # compared with earlier PRs only, and an issue with earlier issues.
        listed = {
            "/issues": [
                entry("Client update fails in a pip-less venv", number=12, pull_request={}),
                entry("Client update fails in a pip-less venv", number=11),
            ],
            "/pulls": [entry("Client update fails in a pip-less venv", number=10)],
        }
        for kind, path, match, other in (("issue", "issues", 11, 12), ("pull", "pull", 10, 11)):
            with self.subTest(kind=kind):
                item = entry("Client update fails in a pip-less venv", number=20)
                api = self.api(item)
                api.pages.side_effect = lambda path, **params: iter(listed[path])
                duplicates.reconcile(api, item, [], CONFIG["duplicates"], kind)
                self.assertEqual({c.args[0] for c in api.pages.call_args_list}, {"/pulls" if kind == "pull" else "/issues"})
                note = api.reconcile_comment.call_args.args[3]
                noun = "pull requests" if kind == "pull" else "issues"
                self.assertTrue(note.startswith(f"These earlier {noun} may cover the same work."), note)
                self.assertIn(f"[#{match}](https://github.com/{REPO}/{path}/{match})", note)
                self.assertNotIn(f"#{other}", note)
                self.assertNotIn("#12", note)

    def test_duplicate_candidates_count_only_earlier_items_of_the_same_kind(self):
        # The limit counts candidates, not the newer items or pull requests
        # that /issues also lists.
        config = CONFIG["duplicates"] | {"candidate_limit": 1}
        item = entry("Sandbox rejects unknown devices", number=20)
        api = self.api(item)
        api.pages.side_effect = lambda path, **params: iter([
            entry("Sandbox rejects unknown devices", number=30),
            entry("Sandbox rejects unknown devices", number=15, pull_request={}),
            entry("Sandbox rejects unknown devices", number=14),
            entry("Sandbox rejects unknown devices", number=13),
        ])
        duplicates.reconcile(api, item, [], config, "issue")
        self.assertIn("#14", api.reconcile_comment.call_args.args[3])
        self.assertNotIn("#13", api.reconcile_comment.call_args.args[3])

    def test_managed_comments_are_idempotent_and_cannot_be_spoofed(self):
        api = GitHub(REPO, "test-only-token", "reflop")
        body = "<!-- reflop-bot:duplicates -->\nPossible match #8"
        forged = {"id": 1, "body": body, "user": CONTRIBUTOR}
        real = {"id": 2, "body": body, "user": BOT}
        with patch.object(api, "repo") as repo:
            api.reconcile_comment(9, [forged, real], "duplicates", "Possible match #8")
            repo.assert_not_called()
            api.reconcile_comment(9, [forged, real], "duplicates", "Possible match #7")
            repo.assert_called_once_with("PATCH", "/issues/comments/2", {"body": body.replace("#8", "#7")})
            repo.reset_mock()
            api.reconcile_comment(9, [forged, real], "duplicates", None)
            repo.assert_called_once_with("DELETE", "/issues/comments/2")

    def test_managed_labels_converge_without_replacing_other_labels(self):
        api = GitHub(REPO, "test-only-token", "reflop")
        current = {"bug", "blocked", "security review"}
        with patch.object(api, "repo") as repo:
            api.update_labels(9, current, {"security review"}, CONFIG["new_labels"], managed={"security review"})
            repo.assert_not_called()
            api.update_labels(9, current, set(), CONFIG["new_labels"], managed={"security review"})
            repo.assert_called_once_with("DELETE", "/issues/9/labels/security%20review")

    def test_transport_does_not_follow_redirects(self):
        api = GitHub(REPO, "test-only-token", "reflop")
        handler = next(handler for handler in api._opener.handlers if isinstance(handler, HTTPRedirectHandler))
        self.assertIsNone(handler.redirect_request(None, None, 302, "", {}, "https://elsewhere.example"))


def ai_label_writes(api):
    return [c.args[2] for c in api.update_labels.call_args_list if c.kwargs.get("managed") == {"ai-assisted"}]


class AiUsageTests(unittest.TestCase):
    def api(self, item, comments=(), role="read"):
        return RepositoryBotTests.api(self, item, [{"filename": "README.md"}], comments, role)

    def test_answer_reads_the_sections_box(self):
        # The section is the answer: ticked means AI tools were used, unticked that they were not.
        self.assertEqual(disclosure.answer(TEMPLATE), disclosure.NONE)
        self.assertEqual(disclosure.answer(USED_AI), disclosure.USED)
        self.assertEqual(disclosure.answer("## AI usage:\n* [X] AI tools helped with docs\n"), disclosure.USED)
        # No section: no answer.
        self.assertIsNone(disclosure.answer(""))
        self.assertIsNone(disclosure.answer(None))
        self.assertIsNone(disclosure.answer("Fixes the worker.\n- [x] AI tools were used in this PR."))
        # Boxes outside the section and a box in an HTML comment do not count.
        self.assertEqual(disclosure.answer(TEMPLATE.replace("- Every bug", "- [x] AI tools; every bug")),
                         disclosure.NONE)
        self.assertEqual(disclosure.answer("### AI Usage\n<!-- - [x] AI tools -->\n- [ ] AI tools\n"),
                         disclosure.NONE)
        self.assertIsNone(disclosure.answer("<!-- ### AI Usage\n- [x] AI tools -->\n"))
        # The section ends at the next heading.
        self.assertEqual(disclosure.answer("### AI Usage\n- [ ] AI tools\n### Notes\n- [x] AI tools\n"),
                         disclosure.NONE)

    def test_answer_is_linear_on_hostile_descriptions(self):
        start = time.perf_counter()
        for body in ("<!--" * 20000, "<!-- -->" * 10000, "### AI Usage\n" + "- [x] [ ]\n" * 8000, "#" * 65536):
            disclosure.answer(body)
        self.assertLess(time.perf_counter() - start, 1.0)

    def test_notice_quotes_the_template_section(self):
        section = disclosure._without_comments(TEMPLATE[TEMPLATE.index("### AI Usage"):])
        self.assertIn("\n".join(line for line in section.splitlines() if line.strip()), disclosure.NOTICE)
        # The template's only checkbox is the AI Usage one.
        self.assertEqual(TEMPLATE.count("- [ ]"), 1)
        self.assertIn("CONTRIBUTING.md#pull-requests", disclosure.NOTICE)

    def test_external_pr_without_the_section_gets_the_notice(self):
        for body in ("", "Fixes the worker.", TEMPLATE[:TEMPLATE.index("### AI Usage")]):
            with self.subTest(body=body[:20]):
                pr = pull(body=body)
                api = self.api(pr)
                process(api, "pull_request_target", event("opened", pr=pr), CONFIG, OWNED)
                api.reconcile_comment.assert_any_call(9, [], "ai-usage", disclosure.NOTICE)
                self.assertEqual(ai_label_writes(api), [])
                self.assertEqual(writes(api), [])

    def test_an_answer_clears_the_notice_and_labels_ai_use(self):
        notice = {"body": f"<!-- reflop-bot:ai-usage -->\n{disclosure.NOTICE}", "user": BOT}
        pr = pull(body=NO_AI)
        api = self.api(pr, comments=[notice])
        process(api, "pull_request_target", event("edited", pr=pr), CONFIG, OWNED)
        api.reconcile_comment.assert_any_call(9, [notice], "ai-usage", None)
        self.assertEqual(ai_label_writes(api), [])

        pr = pull(body=USED_AI)
        api = self.api(pr, comments=[notice])
        process(api, "pull_request_target", event("edited", pr=pr), CONFIG, OWNED)
        api.reconcile_comment.assert_any_call(9, [notice], "ai-usage", None)
        api.update_labels.assert_any_call(9, set(), {"ai-assisted"}, CONFIG["new_labels"], managed={"ai-assisted"})

    def test_unticking_removes_the_label(self):
        pr = pull(body=NO_AI, labels=[{"name": "ai-assisted"}, {"name": "bug"}])
        api = self.api(pr)
        process(api, "pull_request_target", event("edited", pr=pr), CONFIG, OWNED)
        api.update_labels.assert_any_call(9, {"ai-assisted", "bug"}, set(), CONFIG["new_labels"],
                                          managed={"ai-assisted"})

    def test_trusted_authors_get_the_label_but_no_notice(self):
        pr = pull(body=USED_AI, user=MAINTAINER)
        api = self.api(pr, role="write")
        process(api, "pull_request_target", event("opened", pr=pr, sender=MAINTAINER), CONFIG, OWNED)
        api.update_labels.assert_any_call(9, set(), {"ai-assisted"}, CONFIG["new_labels"], managed={"ai-assisted"})
        self.assertNotIn("ai-usage", [c.args[2] for c in api.reconcile_comment.call_args_list])

        pr = pull(body="", user=BOT)
        api = self.api(pr)
        process(api, "pull_request_target", event("opened", pr=pr, sender=MAINTAINER), CONFIG, OWNED)
        self.assertNotIn("ai-usage", [c.args[2] for c in api.reconcile_comment.call_args_list])

    def test_exempt_authors_are_neither_asked_nor_labeled(self):
        owner = {"login": "ChaseungJoon", "type": "User"}
        for body, role in ((USED_AI, "admin"), ("", "admin"), ("", "read")):
            with self.subTest(body=body[:10], role=role):
                pr = pull(body=body, user=owner)
                api = self.api(pr, role=role)
                process(api, "pull_request_target", event("opened", pr=pr, sender=owner), CONFIG, OWNED)
                self.assertEqual(ai_label_writes(api), [])
                self.assertNotIn("ai-usage", [c.args[2] for c in api.reconcile_comment.call_args_list])

    def test_issues_are_not_asked(self):
        issue = entry(body="")
        api = self.api(issue)
        with patch.object(duplicates, "reconcile"):
            process(api, "issues", event("opened", issue=issue), CONFIG, OWNED)
        api.reconcile_comment.assert_not_called()
        api.update_labels.assert_not_called()
