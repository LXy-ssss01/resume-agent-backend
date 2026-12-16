import re
from pathlib import Path

PATH = Path(__file__).resolve().parents[1] / "resources/knowledge.tsv"
WORD = re.compile(r"[a-z0-9-]+|[\u4e00-\u9fff]+")


def terms(text):
    result = set()
    for word in WORD.findall(text.lower()):
        if word.isascii():
            result.add(word)
        else:
            result.update(word[i:i + 2] for i in range(len(word) - 1))
    return result


def retrieve(question):
    query = terms(question)
    scored = []
    for line in PATH.read_text(encoding="utf-8").splitlines():
        fields = line.split("\t", 2)
        if len(fields) < 2:
            continue
        title, body = fields[:2]
        aliases = fields[2].split("|") if len(fields) > 2 else []
        alias_length = max((len(a) for a in aliases if a and a in question), default=0)
        if title.startswith("联系方式｜") and not alias_length:
            continue
        content = title + "\t" + body
        score = len(terms(content) & query) + 100 * alias_length
        if score:
            scored.append((score, content))
    return [content for _, content in sorted(scored, key=lambda item: -item[0])[:3]]
