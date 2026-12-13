# SPDX-License-Identifier: Apache-2.0
import math
import re
from collections import Counter

STOP_WORDS = set("""
a an and are as at be been but by can could did do does for from had has have how i in is it its
may me my of on or our should so than that the their them then there they this to up use using
was we were what when where which who will with would you your reflop issue pull request
actual behavior expected reproduce steps problem result bug feature fix fixes add change
""".split())
TOKEN = re.compile(r"[a-z][a-z0-9_]*")
UNINFORMATIVE = re.compile(r"<!--.*?(?:-->|\Z)|https?://\S+", re.DOTALL | re.IGNORECASE)


def normalizer(groups):
    aliases = {
        alias.casefold(): concept for concept, phrases in groups.items() for alias in phrases
    }
    if not aliases:
        return lambda text: text
    terms = "|".join(re.escape(alias) for alias in sorted(aliases, key=len, reverse=True))
    pattern = re.compile(rf"(?<!\w)(?:{terms})(?!\w)")
    return lambda text: pattern.sub(lambda match: aliases[match[0]], text)


def features(item, normalize):
    title = normalize(UNINFORMATIVE.sub(" ", item["title"].casefold()))
    body = normalize(UNINFORMATIVE.sub(" ", (item.get("body") or "")[:6000].casefold()))
    terms = Counter({word: 3 for word in TOKEN.findall(title) if word not in STOP_WORDS})
    terms.update({word: 1 for word in TOKEN.findall(body) if word not in terms and word not in STOP_WORDS})
    return terms


def find_matches(item, candidates, config):
    normalize = normalizer(config["synonyms"])
    query = features(item, normalize)
    documents = [(candidate["number"], features(candidate, normalize)) for candidate in candidates]
    frequency = Counter(term for _, features_ in documents for term in features_)
    size = len(documents)
    weights = {term: 1 + math.log((size + 1) / (count + 1)) for term, count in frequency.items()}
    rare = 1 + math.log(size + 1)

    def norm(document):
        return math.sqrt(sum((count * weights.get(term, rare)) ** 2 for term, count in document.items()))

    query_norm = norm(query)
    matches = []
    for number, document in documents:
        shared = query.keys() & document.keys()
        if len(shared) < config["min_shared_terms"]:
            continue
        dot = sum(query[term] * document[term] * weights[term] ** 2 for term in sorted(shared))
        score = dot / (query_norm * norm(document))
        if score >= config["threshold"]:
            matches.append((score, number))
    matches.sort(reverse=True)
    return [number for _, number in matches[:config["result_limit"]]]


def reconcile(api, item, comments, config):
    number = item["number"]
    candidates = (
        candidate for candidate in api.pages(
            "/issues", limit=config["candidate_limit"], state="all", sort="created", direction="desc"
        )
        if candidate["number"] < number
    )
    matches = find_matches(item, candidates, config)
    message = None
    if matches:
        links = "\n".join(
            f"- [#{match}](https://github.com/{api.repository}/issues/{match})" for match in matches
        )
        message = f"These earlier issues or pull requests may cover the same work.\n\n{links}"
    api.reconcile_comment(number, comments, "duplicates", message)
