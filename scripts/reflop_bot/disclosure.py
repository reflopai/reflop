# SPDX-License-Identifier: Apache-2.0
"""The AI Usage section of a pull request description (.github/PULL_REQUEST_TEMPLATE.md)."""

import re

NONE = "none"
USED = "used"

_HEADING = re.compile(r"#{1,6}[ \t]+(.*)")
_BOX = re.compile(r"[-*+][ \t]+\[([ xX])\][ \t]+(.*)")

NOTICE = (
    "🤖 **Please answer the AI Usage section** of the pull request description by ticking exactly one box:\n\n"
    "```markdown\n"
    "### AI Usage\n"
    "- [ ] No AI tools were used in this PR.\n"
    "- [ ] AI tools were used to generate/assist with code, tests, or documentation "
    "(please briefly describe how).\n"
    "```\n\n"
    "AI-assisted contributions are welcome when you have reviewed, understood and tested what you submit. "
    "If you tick the second box, say briefly how you used them.\n\n"
    "ℹ️ This comment goes away once you edit the description. See the "
    "[contribution guide](https://github.com/reflopai/reflop/blob/main/CONTRIBUTING.md#pull-requests)."
)


def _without_comments(text):
    """Drop HTML comments (the template's hints) in one pass; an unclosed one runs to the end."""
    out, start = [], 0
    while (open_at := text.find("<!--", start)) != -1:
        out.append(text[start:open_at])
        close_at = text.find("-->", open_at + 4)
        if close_at == -1:
            return "".join(out)
        start = close_at + 3
    out.append(text[start:])
    return "".join(out)


def answer(body):
    """NONE or USED when exactly one box of the AI Usage section is ticked, else None."""
    lines = _without_comments(body or "").splitlines()
    section = None
    for line in lines:
        heading = _HEADING.fullmatch(line.strip())
        if heading:
            if section is not None:
                break
            if heading.group(1).strip().rstrip(":").lower() == "ai usage":
                section = []
            continue
        if section is not None:
            box = _BOX.fullmatch(line.strip())
            if box and box.group(1) != " ":
                section.append(box.group(2).lower())
    if section is None or len(section) != 1:
        return None
    return NONE if section[0].startswith("no ai") else USED
