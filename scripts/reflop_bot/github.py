# SPDX-License-Identifier: Apache-2.0
import json
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlencode
from urllib.request import HTTPRedirectHandler, Request, build_opener


class ApiError(RuntimeError):
    def __init__(self, message, status=None):
        super().__init__(message)
        self.status = status


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        # Never forward an installation token through a redirect.
        return None


class GitHub:
    def __init__(self, repository, token, slug):
        self.repository = repository
        self.bot_login = f"{slug}[bot]"
        self._root = f"/repos/{repository}"
        self._headers = {
            "Authorization": f"Bearer {token}",
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
            "Content-Type": "application/json",
        }
        self._opener = build_opener(NoRedirect())

    def request(self, method, path, data=None):
        body = json.dumps(data).encode() if data is not None else None
        request = Request(f"https://api.github.com{path}", data=body, headers=self._headers, method=method)
        try:
            with self._opener.open(request, timeout=20) as response:
                raw = response.read()
        except HTTPError as error:
            error.close()
            raise ApiError(f"GitHub {method} failed (HTTP {error.code})", error.code) from None
        except (URLError, TimeoutError, OSError):
            raise ApiError(f"GitHub {method} connection failed") from None
        return json.loads(raw) if raw else None

    def repo(self, method, suffix, data=None):
        return self.request(method, f"{self._root}{suffix}", data)

    def pages(self, suffix, limit=None, **params):
        fetched = 0
        page = 1
        while limit is None or fetched < limit:
            query = urlencode(dict(params, per_page=100, page=page))
            items = self.repo("GET", f"{suffix}?{query}")
            yield from (items if limit is None else items[:limit - fetched])
            fetched += len(items)
            if len(items) < 100:
                break
            page += 1

    def role(self, login):
        try:
            result = self.repo("GET", f"/collaborators/{quote(login, safe='')}/permission")
        except ApiError as error:
            if error.status == 404:
                return None
            raise
        if result["role_name"] in {"admin", "maintain"}:
            return result["role_name"]
        permission = result["permission"]
        if permission not in {"admin", "write", "read", "none"}:
            raise ApiError("GitHub returned an unknown repository permission")
        return permission

    def is_bot_comment(self, comment):
        user = comment.get("user") or {}
        return user.get("type") == "Bot" and user.get("login") == self.bot_login

    def reconcile_comment(self, number, comments, kind, message):
        marker = f"<!-- reflop-bot:{kind} -->"
        existing = [
            comment for comment in comments
            if self.is_bot_comment(comment) and (comment.get("body") or "").startswith(f"{marker}\n")
        ]
        if message is None:
            for comment in existing:
                self.repo("DELETE", f"/issues/comments/{comment['id']}")
            return

        body = f"{marker}\n{message}"
        if not existing:
            self.repo("POST", f"/issues/{number}/comments", {"body": body})
            return
        first, *redundant = existing
        if first["body"] != body:
            self.repo("PATCH", f"/issues/comments/{first['id']}", {"body": body})
        for comment in redundant:
            self.repo("DELETE", f"/issues/comments/{comment['id']}")

    def ensure_label(self, name, spec):
        try:
            self.repo("GET", f"/labels/{quote(name, safe='')}")
        except ApiError as error:
            if error.status != 404:
                raise
        else:
            return
        try:
            color, description = spec
            self.repo("POST", "/labels", {"name": name, "color": color, "description": description})
        except ApiError as error:
            # Two runs for different threads may create the same label.
            if error.status != 422:
                raise
            self.repo("GET", f"/labels/{quote(name, safe='')}")

    def update_labels(self, number, current, wanted, definitions, managed=()):
        missing = sorted(wanted - current)
        for label in missing:
            if label in definitions:
                self.ensure_label(label, definitions[label])
        if missing:
            self.repo("POST", f"/issues/{number}/labels", {"labels": missing})
        for label in sorted((current & set(managed)) - wanted):
            try:
                self.repo("DELETE", f"/issues/{number}/labels/{quote(label, safe='')}")
            except ApiError as error:
                if error.status != 404:
                    raise

    def closing_issues(self, number):
        owner, name = self.repository.split("/")
        cursor = None
        while True:
            result = self.request("POST", "/graphql", {
                "query": PR_LINKS,
                "variables": {"owner": owner, "name": name, "number": number, "cursor": cursor},
            })
            if result.get("errors"):
                raise ApiError("GitHub could not verify pull request links")
            pull = result["data"]["repository"]["pullRequest"]
            links = pull["closingIssuesReferences"]
            yield pull, links["nodes"]
            if not links["pageInfo"]["hasNextPage"]:
                return
            cursor = links["pageInfo"]["endCursor"]

    def convert_to_draft(self, pull_id):
        result = self.request("POST", "/graphql", {
            "query": CONVERT_TO_DRAFT,
            "variables": {"id": pull_id},
        })
        if result.get("errors") or not result["data"]["convertPullRequestToDraft"]["pullRequest"]["isDraft"]:
            raise ApiError("GitHub could not convert the pull request to draft")


CONVERT_TO_DRAFT = """
mutation ($id: ID!) {
  convertPullRequestToDraft(input: {pullRequestId: $id}) {
    pullRequest { isDraft }
  }
}
"""

PR_LINKS = """
query ($owner: String!, $name: String!, $number: Int!, $cursor: String) {
  repository(owner: $owner, name: $name) {
    pullRequest(number: $number) {
      id
      state
      baseRefName
      closedAt
      isDraft
      draftHistory: timelineItems(first: 1, itemTypes: [CONVERT_TO_DRAFT_EVENT, READY_FOR_REVIEW_EVENT]) {
        nodes { __typename }
      }
      reopenHistory: timelineItems(last: 1, itemTypes: [REOPENED_EVENT]) {
        nodes { ... on ReopenedEvent { id } }
      }
      latestClosure: timelineItems(last: 1, itemTypes: [CLOSED_EVENT]) {
        nodes { ... on ClosedEvent { id createdAt actor { login } } }
      }
      closingIssuesReferences(first: 50, after: $cursor) {
        nodes { state repository { nameWithOwner } }
        pageInfo { hasNextPage endCursor }
      }
    }
  }
}
"""
