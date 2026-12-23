# SPDX-License-Identifier: Apache-2.0
"""Text with angle brackets in Markdown. GitHub takes `<server>` for an HTML tag and shows nothing (GH#402), except in
code, where the text shows as written and a backslash would show too."""

from __future__ import annotations

import re

# A fenced block (closed, or open to the end of the text), an escaped backslash or backtick, or an inline code span:
# as many backticks at its end as at its start, within one paragraph.
CODE = re.compile(r"^ {0,3}(?P<fence>`{3,}|~{3,})[^\n]*\n(?:.*?^ {0,3}(?P=fence)[`~]*[ \t]*$|.*\Z)"
                  r"|(?P<text>\\[\\`])"
                  r"|(?<!`)(?P<ticks>`+)(?!`)(?:(?!\n[ \t]*\n).)+?(?<!`)(?P=ticks)(?!`)", re.M | re.S)
# What can start a tag, a comment or an autolink, with the backslashes before it.
TAG = re.compile(r"(\\*)<(?=[A-Za-z/!?])")


def outside_code(text: str, change) -> str:
    """text with change() applied to each piece that is not code."""
    out, start = [], 0
    for m in CODE.finditer(text):
        if m["text"]:
            continue
        out += [change(text[start:m.start()]), m[0]]
        start = m.end()
    return "".join(out) + change(text[start:])


def plain(text: str) -> str:
    """Plain text as Markdown that shows its angle brackets. `code` in it stays code. A backslash before a bracket is
    part of the text (`C:\\Users\\<user>`), so it is doubled."""
    return outside_code(text, lambda s: TAG.sub(lambda m: m[1] * 2 + "\\<", s))
