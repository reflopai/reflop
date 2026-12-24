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
TABLE = re.compile(r"[ \t]*(?=[^\n]*\|)[-|:]+(?:[ \t]+[-|:]+)*[ \t]*$", re.M)          # the line below the header of a table
QUOTE = re.compile(r"[^>\n]*> ?")
# What can start a tag, a comment or an autolink, with the backslashes before it.
TAG = re.compile(r"(\\*)<(?=[A-Za-z/!?])")


def lines_of(text: str) -> list[str]:
    return re.findall(r"[^\n]*\n|[^\n]+", text)


def blocks(text: str) -> tuple[list[tuple[bool, str]], bool]:
    """[(is code, piece)] for the fenced and indented code blocks of a document and the text between them, and whether
    it ends in a paragraph. It knows lists, block quotes, headings and rules. HTML blocks count as text, and a quote
    ends at the first line without its mark."""
    pieces: list[tuple[bool, str]] = []
    items: list[int] = []                                 # the column where the text of each open list item starts
    fence, para, bare = None, False, False                # in a fence, below a line of a paragraph, below an empty item
    lazy = False                                          # that paragraph is in a block quote above
    table = False                                         # in a table: a span ends with its row
    new = True                                            # the next line of text starts a piece: spans end with a block
    lines = lines_of(text)[::-1]
    while lines:
        line = lines.pop()
        flat = line.expandtabs(4)
        at, code = len(flat) - len(flat.lstrip(" ")), False
        base = items[-1] if items else 0
        if not line.strip():
            code, para, table = fence is not None, False, False
            if bare:
                items.pop()
            bare = False
        elif fence and at >= base:
            end, code = line.strip(), True
            if len(end) >= len(fence) and set(end) == {fence[0]} and at < base + 4:
                fence = None
        else:
            fence, bare = None, False
            item = LIST_ITEM.match(flat, at)
            if item and para and not lazy and at >= base and (item[2] is None or item[1] not in (None, "1")):
                item = None                               # an empty item or a number other than 1 is part of the text
            starts = at < max((i for i in items if i <= at), default=0) + 4 and bool(
                item or flat[at] == ">" or FENCE.match(flat, at) or HEADING.match(flat, at))
            while items and at < items[-1] and (starts or not para):
                items.pop()
                para = False
            para = para and not (lazy and starts)
            lazy = lazy and para
            table = table and not starts or bool(lines and TABLE.match(lines[-1]))
            new = new or starts or not para or table
            while True:
                base = items[-1] if items else 0
                if at >= base + 4:                        # deeper lines of a paragraph are part of it
                    code = not para
                elif m := FENCE.match(flat, at):
                    fence, code, para = m[1], True, False
                elif flat[at] == ">":
                    quote = [line]
                    while lines and re.match(rf" {{{base},{base + 3}}}>", lines[-1].expandtabs(4)):
                        quote.append(lines.pop())
                    marks = [QUOTE.match(q)[0] for q in quote]
                    inner, para = blocks("".join(q[len(m):] for q, m in zip(quote, marks)))
                    rest = iter(marks)
                    pieces += [(c, "".join(next(rest) + q for q in lines_of(piece))) for c, piece in inner]
                    lazy, new, line = para, not para, ""
                elif HEADING.match(flat, at) or para and not lazy and UNDERLINE.match(flat, at):
                    para = False
                elif item:
                    para, bare = False, item[2] is None
                    at = item.end() + bare
                    # After five spaces or more the text is an indented block, one space in.
                    items.append(at if len(item[2] or "") < 5 else item.start(2) + 1)
                    if not bare:
                        item = LIST_ITEM.match(flat, at)
                        continue
                else:
                    para = True
                break
        if code or new or not pieces:
            pieces.append((code, line))
        else:
            pieces[-1] = (pieces[-1][0], pieces[-1][1] + line)
        new = code
    return pieces, para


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
    return "".join(piece if code else outside_spans(piece, change) for code, piece in blocks(text)[0])


def plain(text: str) -> str:
    """One line of plain text as Markdown that shows its angle brackets. `code` in it stays code. A backslash before a
    bracket is part of the text (`C:\\Users\\<user>`), so it is doubled."""
    return outside_spans(text, lambda s: TAG.sub(lambda m: m[1] * 2 + "\\<", s))
