# SPDX-License-Identifier: Apache-2.0
"""Maintainer command names and authorization."""

MAINTAINERS = frozenset({"admin", "maintain"})
OVERRIDES = frozenset({"allow", "skip-labels", "ignore-duplicates"})
COMMANDS = OVERRIDES | {"recheck"}


def parse(body):
    prefix = "/reflop-bot "
    return body[len(prefix):] if body.startswith(prefix) and body[len(prefix):] in COMMANDS else None


def active_overrides(comments, role):
    return {
        command
        for comment in comments
        if (command := parse(comment.get("body") or "")) in OVERRIDES
        and role(comment.get("user")) in MAINTAINERS
    }
