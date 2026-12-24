# SPDX-License-Identifier: Apache-2.0
"""Text with angle brackets in Markdown. GitHub takes `<server>` for an HTML tag and shows nothing (GH#402), except in
code, where the text shows as written and a backslash would show too."""

from __future__ import annotations

import re

# An escaped backslash or backtick, or an inline code span: as many backticks at its end as at its start, within one
# paragraph.
SPAN = re.compile(r"(?P<text>\\[\\`])|(?<!`)(?P<ticks>`+)(?!`)(?:(?!\n[ \t]*\n).)+?(?<!`)(?P=ticks)(?!`)", re.S)
# What starts a block at some column of a line. A fence of backticks has no other backtick on its line: that would be an
# inline span.
FENCE = re.compile(r"(`{3,}(?=[^`\n]*$)|~{3,})", re.M)
HEADING = re.compile(r"#{1,6}(?:\s|\Z)|(?:\*[ \t]*){3,}$|(?:_[ \t]*){3,}$|(?:-[ \t]*){3,}$", re.M)      # or a rule
UNDERLINE = re.compile(r"(?:=+|-+)[ \t]*$", re.M)            # makes the paragraph above it a heading
LIST_ITEM = re.compile(r"(?:[-+*]|(\d{1,9})[.)])(?:( +)(?=\S)|(?=\s*\Z))")
# What can start a tag, a comment or an autolink, with the backslashes before it.
TAG = re.compile(r"(\\*)<(?=[A-Za-z/!?])")


def blocks(text: str):
    """(is code, piece) for the fenced and indented code blocks of a document and the text between them. It knows
    lists, headings and rules; block quotes and HTML blocks count as text."""
    items: list[int] = []                                 # the column where the text of each open list item starts
    fence, para, bare = None, False, False                # in a fence, below a line of a paragraph, below an empty item
    prose: list[str] = []
    for line in re.findall(r"[^\n]*\n|[^\n]+", text):
        flat = line.expandtabs(4)
        at, code = len(flat) - len(flat.lstrip(" ")), False
        if not line.strip():
            code, para = fence is not None, False
            if bare:
                items.pop()
            bare = False
        elif fence and at >= (items[-1] if items else 0):
            end, code = line.strip(), True
            if len(end) >= len(fence) and set(end) == {fence[0]} and at < (items[-1] if items else 0) + 4:
                fence = None
        else:
            fence, bare = None, False
            outer = max((i for i in items if i <= at), default=0)
            starts = at < outer + 4 and any(rx.match(flat, at) for rx in (FENCE, HEADING, LIST_ITEM))
            while items and at < items[-1] and (starts or not para):
                items.pop()
                para = False
            if starts or not para or flat[at] == "|":     # an inline span ends with its block or table row
                yield False, "".join(prose)
                prose.clear()
            while True:
                deep = at >= (items[-1] if items else 0) + 4
                if deep and not para:
                    code = True
                elif not deep and (m := FENCE.match(flat, at)):
                    fence, code, para = m[1], True, False
                elif not deep and (HEADING.match(flat, at) or para and UNDERLINE.match(flat, at)):
                    para = False
                elif not deep and (m := LIST_ITEM.match(flat, at)) and not (para and (m[2] is None or m[1] not in (None, "1"))):
                    para, bare = False, m[2] is None
                    text_at = m.end() if m[2] else m.end() + 1
                    # After five spaces or more the text is an indented block, one space in.
                    items.append(text_at if len(m[2] or "") < 5 else m.start(2) + 1)
                    at = text_at
                    if not bare:
                        continue
                else:
                    para = True
                break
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
