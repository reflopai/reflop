# SPDX-License-Identifier: Apache-2.0
import json
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import Mock, call, patch
from urllib.request import HTTPRedirectHandler

from scripts.reflop_bot import commands, duplicates, gate, labeler, review, watchdog
from scripts.reflop_bot.__main__ import process
from scripts.reflop_bot.github import ApiError, GitHub

ROOT = Path(__file__).resolve().parents[2]
CONFIG = json.loads((ROOT / ".github/repository-bot.json").read_text())
OWNED = watchdog.owned_paths((ROOT / ".github/CODEOWNERS").read_text())
REPO = CONFIG["repository"]
CONTRIBUTOR = {"login": "guest", "type": "User"}
MAINTAINER = {"login": "maintainer", "type": "User"}
BOT = {"login": "reflop[bot]", "type": "Bot"}
CLOSED_AT = "2026-12-13T12:00:00Z"
BEFORE_CLOSE = "2026-12-13T11:59:00Z"


def entry(title="Worker crashes in sandbox", body="", **fields):
    return {"number": 9, "title": title, "body": body, "labels": [], "user": CONTRIBUTOR, "state": "open"} | fields


def pull(**fields):
    return entry(draft=True, head={"sha": "one"}, base={"sha": "base", "ref": "main"}, changed_files=1) | fields


def issue_link(repository=REPO, state="OPEN"):
    return {"state": state, "repository": {"nameWithOwner": repository}}


def closure(login):
    return {"id": "close-1", "createdAt": CLOSED_AT, "actor": {"login": login}}


def history(*links, draft=True, was_ready=False, converted=None, reopened=None, base="main", closed_by=None):
    nodes = [{"__typename": "ReadyForReviewEvent"}] if was_ready else []
    if converted:
        nodes = [{"__typename": "ConvertToDraftEvent", "createdAt": converted}]
    return {
        "state": "CLOSED" if closed_by else "OPEN",
        "baseRefName": base,
        "closedAt": CLOSED_AT if closed_by else None,
        "isDraft": draft,
        "draftHistory": {"nodes": nodes},
        "reopenHistory": {"nodes": [{"id": "reopen-1", "createdAt": reopened}] if reopened else []},
        "latestClosure": {"nodes": [closure(closed_by)] if closed_by else []},
    }, list(links)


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
        latest = {}

        def repo(method, path, data=None):
            if method == "PATCH" and path == f"/pulls/{item['number']}":
                latest["state"] = data["state"].upper()
                if data["state"] == "closed":
                    latest["closedAt"] = CLOSED_AT
                    latest["latestClosure"] = {"nodes": [closure(api.bot_login)]}
            return deepcopy(item) | {"state": latest.get("state", item["state"]).lower()}

        def closing_issues(number):
            pages = [history(issue_link())] if links is None else links
            return ((snapshot | latest, issues) for snapshot, issues in pages)

        api.role.side_effect = lambda login: "maintain" if login == MAINTAINER["login"] else role
        api.repo.side_effect = repo
        api.pages.side_effect = lambda path, **kwargs: iter(
            files if path.endswith("/files") else comments if path.endswith("/comments") else []
        )
        api.closing_issues.side_effect = closing_issues
        return api

    def test_external_issue_labels_without_closing(self):
        issue = entry()
        api = self.api(issue)
        process(api, "issues", event("opened", issue=issue), CONFIG, OWNED)
        api.update_labels.assert_called_once()
        self.assertEqual(api.update_labels.call_args.args[2], {"area: worker", "area: reflopd", "bug"})
        self.assertTrue(all(call.args[0] == "GET" for call in api.repo.call_args_list))

    def test_rejects_non_draft_without_valid_link_and_leaves_security_flag(self):
        pr = pull(draft=False)
        api = self.api(pr, [{"filename": "server/worker/reflop_worker/validate.py"}], links=[
            history(issue_link("fork/reflop"), issue_link(state="CLOSED"), draft=False),
        ])
        draft_pr = process(api, "pull_request_target", event("opened", pr=pr), CONFIG, OWNED)
        self.assertEqual(api.update_labels.call_args_list[0].args[2], {"security review"})
        note = api.reconcile_comment.call_args_list[0].args
        self.assertEqual(note[2], "gate")
        self.assertIn(gate.LINK_REQUIRED, note[3])
        self.assertIsNone(draft_pr)
        api.repo.assert_any_call("PATCH", "/pulls/9", {"state": "closed"})
        self.assertEqual(api.closing_issues.call_count, 3)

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
        api = self.api(pr, [{"filename": "README.md"}], links=[history(issue_link(), draft=False)])
        draft_pr = process(api, "pull_request_target", event("ready_for_review", pr=pr), CONFIG, OWNED)
        self.assertTrue(all(call.args[0] == "GET" for call in api.repo.call_args_list))
        self.assertIsNone(draft_pr)

    def test_fresh_links_can_prevent_closure(self):
        pr = pull()
        api = self.api(pr)
        trace = Mock()
        trace.attach_mock(api.closing_issues, "check")
        trace.attach_mock(api.reconcile_comment, "notice")
        api.closing_issues.side_effect = [iter([history()]), iter([history(issue_link())])]
        self.assertEqual(gate.enforce(api, pr, [], True), (False, False))
        api.repo.assert_not_called()
        self.assertEqual([item[0] for item in trace.mock_calls], ["check", "notice", "check", "notice"])
        api.reconcile_comment.assert_called_with(9, [], "gate", None)

    def test_link_fixed_during_gate_requests_a_draft_for_a_ready_pr(self):
        pr = pull(draft=False)
        api = self.api(pr)
        api.closing_issues.side_effect = [iter([history(draft=False)]), iter([history(issue_link(), draft=False)])]
        self.assertEqual(gate.enforce(api, pr, [], False), (False, True))
        api.repo.assert_not_called()

    def test_gate_recovers_its_own_close_after_a_concurrent_change(self):
        changes = {
            "linked an issue": (history(issue_link(), closed_by=BOT["login"]), False),
            "retargeted": (history(base="other", closed_by=BOT["login"]), True),
            "reopened": (history(reopened=BEFORE_CLOSE, closed_by=BOT["login"]), False),
        }
        for change, (after, out_of_scope) in changes.items():
            with self.subTest(change=change):
                pr = pull()
                api = self.api(pr)
                api.closing_issues.side_effect = [iter([history()]), iter([history()]), iter([after])]
                self.assertEqual(gate.enforce(api, pr, [], True), (out_of_scope, False))
                self.assertEqual(api.repo.call_args_list, [
                    call("PATCH", "/pulls/9", {"state": "closed"}),
                    call("PATCH", "/pulls/9", {"state": "open"}),
                ])
                api.reconcile_comment.assert_called_with(9, [], "gate", None)

    def test_gate_does_not_reopen_a_maintainer_close(self):
        pr = pull()
        api = self.api(pr)
        api.closing_issues.side_effect = [
            iter([history()]), iter([history()]), iter([history(issue_link(), closed_by=MAINTAINER["login"])]),
        ]
        self.assertEqual(gate.enforce(api, pr, [], True), (True, False))
        api.repo.assert_called_once_with("PATCH", "/pulls/9", {"state": "closed"})

    def test_gate_keeps_its_notice_when_the_read_after_closing_still_shows_open(self):
        pr = pull()
        api = self.api(pr)
        api.closing_issues.side_effect = [iter([history()]) for _ in range(3)]
        self.assertEqual(gate.enforce(api, pr, [], True), (True, False))
        api.reconcile_comment.assert_called_once()
        api.repo.assert_called_once_with("PATCH", "/pulls/9", {"state": "closed"})

    def test_gate_recovers_a_close_even_when_the_response_times_out(self):
        pr = pull()
        api = self.api(pr)
        api.closing_issues.side_effect = [
            iter([history()]), iter([history()]), iter([history(issue_link(), closed_by=BOT["login"])]),
        ]
        api.repo.side_effect = [ApiError("close timed out"), pr]
        with self.assertRaisesRegex(ApiError, "close timed out"):
            gate.enforce(api, pr, [], True)
        api.repo.assert_called_with("PATCH", "/pulls/9", {"state": "open"})

    def test_ready_pr_with_an_issue_requests_conversion_and_stays_open(self):
        pr = pull(draft=False)
        for action in ("opened", "edited"):
            with self.subTest(action=action):
                links = [history(issue_link(), draft=False)]
                api = self.api(pr, [{"filename": "README.md"}], links=links)
                draft_pr = process(api, "pull_request_target", event(action, pr=pr), CONFIG, OWNED)
                self.assertEqual(draft_pr, 9)
                self.assertTrue(all(call.args[0] == "GET" for call in api.repo.call_args_list))

    def test_ready_pr_with_a_prior_draft_does_not_get_converted_again(self):
        pr = pull(draft=False)
        links = [history(issue_link(), draft=False, converted=BEFORE_CLOSE)]
        api = self.api(pr, [{"filename": "README.md"}], links=links)
        draft_pr = process(api, "pull_request_target", event("opened", pr=pr), CONFIG, OWNED)
        self.assertIsNone(draft_pr)
        self.assertTrue(all(call.args[0] == "GET" for call in api.repo.call_args_list))

    def test_live_maintainer_allow_wins_before_and_after_the_close(self):
        pr = pull()
        allow = {"id": 17, "body": "/reflop-bot allow", "user": MAINTAINER, "updated_at": BEFORE_CLOSE}
        for first_visible in (2, 3):
            with self.subTest(first_visible=first_visible):
                api = self.api(pr, [{"filename": "README.md"}], links=[history()])
                comment_reads = 0

                def pages(path, *, first_visible=first_visible, **kwargs):
                    nonlocal comment_reads
                    if path.endswith("/comments"):
                        comment_reads += 1
                        return iter([allow] if comment_reads >= first_visible else [])
                    if path.endswith("/files"):
                        return iter([{"filename": "README.md"}])
                    return iter([])

                api.pages.side_effect = pages
                process(api, "pull_request_target", event("opened", pr=pr), CONFIG, OWNED)
                updates = [call for call in api.repo.call_args_list if call.args[0] == "PATCH"]
                states = [{"state": "closed"}, {"state": "open"}] if first_visible == 3 else []
                self.assertEqual(updates, [call("PATCH", "/pulls/9", data) for data in states])
                api.reconcile_comment.assert_any_call(9, [allow], "gate", None)

    def test_queued_allow_restores_only_a_bot_close_after_the_command(self):
        pr = pull(state="closed")
        issue = {"number": pr["number"], "state": "open", "pull_request": {}}
        allow = {"id": 17, "body": "/reflop-bot allow", "user": MAINTAINER, "updated_at": BEFORE_CLOSE}
        queued = event("created", issue=issue, sender=MAINTAINER) | {"comment": allow}
        for closer, command_time, expected in (
            (BOT["login"], BEFORE_CLOSE, True),
            (MAINTAINER["login"], BEFORE_CLOSE, False),
            (BOT["login"], "2026-12-13T12:01:00Z", False),
        ):
            with self.subTest(closer=closer, command_time=command_time):
                live_allow = allow | {"updated_at": command_time}
                api = self.api(pr, [{"filename": "README.md"}], comments=[live_allow], links=[history(closed_by=closer)])
                with patch.object(duplicates, "reconcile") as advise:
                    process(api, "issue_comment", queued, CONFIG, OWNED)
                    if expected:
                        advise.assert_called_once_with(api, pr | {"state": "open"}, [live_allow], CONFIG["duplicates"])
                    else:
                        advise.assert_not_called()
                updates = [call for call in api.repo.call_args_list if call.args[0] == "PATCH"]
                self.assertEqual(updates, [call("PATCH", "/pulls/9", {"state": "open"})] if expected else [])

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
            report.assert_called_once_with(api, issue, [], CONFIG["duplicates"])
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
        api.repo.assert_any_call("PATCH", "/pulls/9", {"state": "closed"})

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

    def test_type_labels_preserve_maintainer_triage(self):
        issue = entry(labels=[{"name": "enhancement"}, {"name": "blocked"}])
        self.assertEqual(labeler.classify(issue, "issue", set(), CONFIG), {"area: reflopd", "area: worker"})
        self.assertEqual(labeler.classify(entry("Refresh dependencies"), "pull", {"go.sum"}, CONFIG), {"dependencies"})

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
            entry("OOM with quantized attention", number=8, pull_request={}),
            entry("Quantized attention CUDA out of memory", number=21),
            entry("Out of memory installing Python", number=7),
            entry("Sandbox rejects unknown devices", number=5),
        ])
        duplicates.reconcile(api, issue, [], CONFIG["duplicates"])
        api.repo.assert_not_called()
        note = api.reconcile_comment.call_args.args[3]
        self.assertIn("#8", note)
        self.assertNotIn("#21", note)
        self.assertNotIn("#7", note)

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
