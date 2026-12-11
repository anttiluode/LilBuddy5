"""Recognize complete tool lines in newly authored text."""
import re

LINE = re.compile(r"^[ \t]*(?:/(news|clock|look)|\[(news|clock|look)\]|(?:/peer|\[peer\])[ \t]+([^\r\n]+?))[ \t]*$", re.I)


def command(text, final=False):
    offset = 0
    fenced = False
    for line in text.splitlines(keepends=True):
        body = line.rstrip("\r\n")
        if body.lstrip().startswith(("```", "~~~")):
            fenced = not fenced
        match = None if fenced else LINE.fullmatch(body)
        if match and (final or len(body) < len(line) or body.strip().endswith("]")):
            kind = (match[1] or match[2] or "ask_peer").lower()
            return kind, (match[3] or "").strip(), offset + len(body)
        offset += len(line)
    return None
