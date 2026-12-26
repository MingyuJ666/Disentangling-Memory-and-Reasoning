"""Training-only proxy for agreement with typed StrategyQA reference steps."""
import re
from functools import lru_cache

STOP = set("a an the is are it in on of for to and as that was were this by with from be at or".split())


def features(text):
    words = [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOP]
    return set(words) | set(zip(words, words[1:]))


@lru_cache(maxsize=8)
def marker_pattern(markers):
    return re.compile("|".join(f"(?P<{kind}>{re.escape(marker.strip())})"
                               for kind, marker in markers))


def process_score(text, references, prompts):
    """Ordered one-to-one matching by type and lexical F1. Repetitions cost precision."""
    markers = marker_pattern(tuple((k, prompts[k]) for k in ('memory','reason','answer')))
    matches = list(markers.finditer(text))
    steps = []
    for i, marker in enumerate(matches):
        if marker.lastgroup == 'answer':
            break
        end = matches[i+1].start() if i+1 < len(matches) else len(text)
        content = re.sub(r'<\w+_\d+>', '', text[marker.end():end]).split('The answer is:')[0]
        if content.strip():
            steps.append((marker.lastgroup, features(content)))
    if not steps or not references:
        return 0.0
    scores = [0.0] * (1 + len(references))
    for kind, words in steps:
        prev = scores.copy()
        for j, (ref_kind, ref) in enumerate(references, 1):
            f1 = 2*len(words & ref)/max(1, len(words)+len(ref)) if kind == ref_kind else 0
            scores[j] = max(scores[j-1], prev[j], prev[j-1]+f1)
    return 2*scores[-1]/(len(steps)+len(references))
