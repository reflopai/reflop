# reFLOP repository bot

[Repository bot](../.github/workflows/repository-bot.yml) runs on GitHub-hosted
CPU runners. It uses the GitHub App installed on `reflopai/reflop`. GitHub
Actions supplies the events, so the App can keep webhooks disabled.

## What runs

| Feature | Behavior |
|---|---|
| Auto-labeler | Adds component labels to external PRs from their changed paths, plus `documentation` when every changed file is documentation and `dependencies` when a dependency file changes. It ignores titles and descriptions, and it does not label issues. An existing type label takes precedence. Suggested labels are additive, so maintainers can keep their own labels. |
| Contribution gate | Comments on external PRs targeting `main` that lack an open issue in this repository. The comment asks whether an issue exists, explains how to link it, and asks the contributor to open one first if there is none. The bot never closes the PR, and it removes the comment once GitHub recognizes a link through a closing keyword or the Development sidebar. A separate job converts unlinked PRs that open as ready to drafts, and the comment tells the contributor to mark the PR ready after linking. The bot drafts a PR only once; if the contributor marks an unlinked PR ready, the comment asks them to convert it back to a draft until the issue is linked. Linked PRs keep the state their author chose. |
| AI usage disclosure | Reads the AI Usage section that [the pull request template](../.github/PULL_REQUEST_TEMPLATE.md) adds to every new PR description. The section has one box: ticked means AI tools were used, unticked that they were not. When an external PR's description has no AI Usage section, the bot comments with the section to copy; the comment goes away once the description has it. On any PR whose description ticks the box, it adds the `ai-assisted` label, and it removes the label if the box is unticked. It does not judge the answer or block the PR. PRs by the logins in `ai_exempt_authors` (in the bot configuration; now `chaseungjoon`) get neither the comment nor the label. |
| Security watchdog | Labels PRs from any author, including bots and maintainers, when a changed path matches [CODEOWNERS](../.github/CODEOWNERS). It checks both sides of renames and adds the `security review` label if GitHub returns an incomplete file list. GitHub requests code owner review when a PR is ready. Approval is enforced only if the branch ruleset requires it (step 3 below). |
| Duplicate detector | Ranks earlier items of the same kind, including closed ones, by weighted title and body terms with project-specific synonyms: an issue is compared with earlier issues and a PR with earlier PRs. A PR is never compared with issues, because the contribution gate already requires it to link one. The detector checks the newest 300 earlier items of that kind and links up to three matches in one editable comment. A maintainer decides whether the items are duplicates. |
| CodeRabbit trigger | Adds the `coderabbit: ci approved` label when GitHub starts the PR's CI workflow. The bot checks that the CI run matches the current PR head before applying the label. The label starts a hosted review, including on a draft PR. One editable comment names the approved commit, such as "GitHub started CI for `ff7c0a7`", and holds its full SHA in a hidden line. |

The bot checks live repository permissions. Human authors with write,
maintain, or admin access are exempt from the external contribution rules.
GitHub bot accounts are also exempt. If GitHub cannot verify permissions
or links, the bot stops without commenting or drafting.

Issue creation, edits, and reopening run triage. PR creation, edits,
reopening, pushes, and draft transitions run the gate, the watchdog and the
AI usage check.
Duplicate suggestions refresh on opening, editing, reopening, or a
maintainer recheck. If a linked issue closes without a PR event, the next
PR check uses the issue's current state.

The bot uses GitHub's first recorded draft transition to avoid converting
a previously drafted PR back to draft when a contributor marks it ready.

Linking an issue in the description fires an edit event, so the notice
clears right away. Linking through the Development sidebar fires no PR
event. The notice then clears when GitHub starts CI for the PR, on the
next push or edit, or after `/reflop-bot recheck`. A closing keyword in a
PR comment is only a mention: GitHub does not link the issue, so the
notice stays.

## Maintainer commands

Post one exact command as the entire body of a regular issue or PR comment.
Commands require maintain or admin access. An @-mention has no command effect.

| Command | Effect |
|---|---|
| `/reflop-bot allow` | Exempts a PR from automatic drafting and the issue-link notice, and removes the notice. |
| `/reflop-bot skip-labels` | Pauses automatic path-based labels. Edit existing labels in GitHub to correct them. |
| `/reflop-bot ignore-duplicates` | Removes the bot's duplicate suggestion and suppresses future suggestions on this item. |
| `/reflop-bot recheck` | Re-runs the applicable checks against the current open issue or PR. |

To remove an exemption, delete its command comment and post
`/reflop-bot recheck`. These commands affect triage and the contribution
gate. Security review follows the repository ruleset, including any
explicit bypasses administered there. The command code is in
[`scripts/reflop_bot/commands/`](../scripts/reflop_bot/commands/).

## Enable in GitHub

1. Check the App's repository permissions. Grant **Issues** and **Pull
   requests** read/write. **Metadata** read is implicit. If permissions change,
   approve the update on the installed App. The workflow reads the numeric
   App ID from `REFLOP_BOT_APP_ID` and the private key from the repository
   secret `REFLOP_BOT_PRIVATE_KEY`.
2. In the Actions event policy scoped to `.github/workflows/repository-bot.yml`,
   allow `issues`, `issue_comment`, `pull_request_target`, and `workflow_run`.
   Under Actions settings, set fork PR approvals to **Require approval for
   all external contributors**. Review the
   [GitHub Actions security guidance](https://docs.github.com/en/actions/reference/security/securely-using-pull_request_target).
3. In a branch ruleset for `main`, require a pull request before merging,
   require at least one approval and code owner review, and dismiss stale
   approvals on new commits. The minimum approval also covers changes the
   watchdog flags when the file list is incomplete. Review the bypass list
   before enabling the rule. The checked-in file names the current
   administrator, `@chaseungjoon`. Assign another maintainer with write access
   or a visible team with write access so that a code owner can approve PRs
   authored by the current administrator. See
   [GitHub's code owner requirements](https://docs.github.com/en/repositories/managing-your-repositorys-settings-and-features/customizing-your-repository/about-code-owners)
   and [ruleset settings](https://docs.github.com/en/repositories/configuring-branches-and-merges-in-your-repository/managing-rulesets/available-rules-for-rulesets).
4. In CodeRabbit's repository review settings, set **Configuration source**
   to **Default branch** so existing fork PRs use the merged
   [configuration](../.coderabbit.yaml) too. That file disables opening and
   push reviews and enables reviews requested by the CI approval label. It
   also turns off CodeRabbit's review status messages, such as the notice
   that a review was skipped.
   See [CodeRabbit's configuration branch settings](https://docs.coderabbit.ai/configuration/branch).

After deployment, open a ready fork PR linked to an open issue. Confirm that
it stays ready and CodeRabbit waits. Approve CI from a maintainer account
and confirm that CI starts, the label appears, and CodeRabbit starts a
review. Open another ready fork PR without a link and confirm that it
receives the issue-link comment, becomes a draft and stays open. Link an
issue in its description and confirm the comment goes away. For a PR
touching an owned path, confirm GitHub blocks merging until review. Check
the Actions run for any policy or token errors.

## Code and configuration

The entry point in [`scripts/reflop_bot/`](../scripts/reflop_bot/) reads
GitHub's event JSON, loads policy from the trusted checkout, and routes
each event to the applicable modules. The GitHub adapter reads live state,
paginates results, and reconciles labels and App-authored comments. Actions
queues runs for each issue or PR, and the bot checks current state on each
run. Its label events are outside the trigger list, and its
comments cannot trigger the command handler.

[Bot configuration](../.github/repository-bot.json) defines component
path prefixes, the documentation and dependency paths, the type labels
that block those two suggestions, new label definitions, and duplicate
search limits and synonyms. The bot creates new labels on
first use. Pre-existing GitHub labels keep their names and descriptions.
Edit [CODEOWNERS](../.github/CODEOWNERS) to change security coverage. Use
root-anchored literal files or directories with a trailing slash so both
GitHub and the watchdog apply the same rules.

The triage and review-label jobs check out only `main`. Python starts in isolated
mode with site imports disabled and loads the code-owned bot package
directly. The workflow processes PR text, issue links, and filenames as
data, uses a read-only checkout token with
credential persistence disabled, and passes a repository-scoped App token
only to the bot step. The token action revokes that token after the job.
The API client sends requests only to `api.github.com` and rejects redirects.

Draft conversion uses a separate job with GitHub's short-lived job token
and `contents: write` and `pull-requests: write`. GitHub checks contents
write access for the draft mutation. The job checks for a current maintainer
exemption and verifies that the PR is still open on `main`, has never
been a draft, and still has no open issue link. It runs inline workflow commands with no checkout or App key.

The existing PR CI workflow handles builds and their artifacts separately.
The review trigger consumes GitHub's CI start metadata and checks the
live head before applying the label. A new push clears the previous
revision's label. GitHub queues both label operations by source repository
and branch so a push cannot clear the same revision's approval while the
CI start job applies it. The bot also removes the label if it detects a
head change during the label write. CodeRabbit reviews the PR head it
sees when it processes the label event.

Run the bot tests from the repository root with Python 3.10 or later.

```sh
python3 -m unittest discover -s tests/bot -v
```

Future correctness, performance, and Modal runs belong in separate workflows.
Keep the App token and private key out of jobs that execute PR code. An
integration can use a verified maintainer request to select an exact
revision, then run the existing test or benchmark tools in an isolated
runner with a separate approval and budget for paid capacity.
