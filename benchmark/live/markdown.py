# SPDX-License-Identifier: Apache-2.0
"""Text with angle brackets in Markdown. GitHub takes `<server>` for an HTML tag and shows nothing (GH#402), except in
code, where the text shows as written and a backslash would show too."""

from __future__ import annotations

import re

# An escaped backslash or backtick, or an inline code span: as many backticks at its end as at its start, within one
# paragraph.
SPAN = re.compile(r"(?P<text>\\[\\`])|(?<!`)(?P<ticks>`+)(?!`)(?:(?!\n[ \t]*\n).)+?(?<!`)(?P=ticks)(?!`)", re.S)
# The first line of a fenced block. After backticks it holds no other backtick: that would be an inline span.
FENCE = re.compile(r"([ \t]*)(`{3,}(?=[^`\n]*$)|~{3,})", re.M)
INDENT = re.compile(r" {4}| {0,3}\t")
LIST_ITEM = re.compile(r" {0,3}(?:[-+*]|\d{1,9}[.)])[ \t]")
# What can start a tag, a comment or an autolink, with the backslashes before it.
TAG = re.compile(r"(\\*)<(?=[A-Za-z/!?])")


def blocks(text: str):
    """(is code, piece) for the fenced and indented code blocks of a document and the text between them."""
    fence, in_list, was_blank, was_indented = None, False, True, False
    prose: list[str] = []
    for line in re.findall(r"[^\n]*\n|[^\n]+", text):
        blank, indented, code = not line.strip(), bool(INDENT.match(line)), True
        if fence:
            end = line.strip()
            if len(end) >= len(fence) and set(end) == {fence[0]} and (in_list or not indented):
                fence = None
        elif (m := FENCE.match(line)) and (in_list or not indented):
            fence = m[2]
        elif not blank and indented and (was_blank or was_indented) and not in_list:
            was_indented = True                           # deeper text below a list item is part of the item, not code
        else:
            code = was_indented = False
            if not blank:
                in_list = bool(LIST_ITEM.match(line)) or in_list and (line[0] in " \t" or not was_blank)
        was_blank = blank
        if code:
            yield False, "".join(prose)
            prose.clear()
            yield True, line
        else:
            prose.append(line)
    yield False, "".join(prose)


def outside_spans(text: str, change) -> str:
    """text with change() applied to each piece that is not an inline code span."""
    out, start = [], 0
    for m in SPAN.finditer(text):
        if m["text"]:
            continue
        out += [change(text[start:m.start()]), m[0]]
        start = m.end()
    return "".join(out) + change(text[start:])


def outside_code(text: str, change) -> str:
    """A document with change() applied to each piece that is not code."""
    return "".join(piece if code else outside_spans(piece, change) for code, piece in blocks(text))


def plain(text: str) -> str:
    """One line of plain text as Markdown that shows its angle brackets. `code` in it stays code. A backslash before a
    bracket is part of the text (`C:\\Users\\<user>`), so it is doubled."""
    return outside_spans(text, lambda s: TAG.sub(lambda m: m[1] * 2 + "\\<", s))
