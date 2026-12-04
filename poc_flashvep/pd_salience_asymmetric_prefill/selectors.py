"""Estimate editable context importance without reference answers."""
from collections import Counter
import math
import random
import re


STOP = set("the a an to in of for it with is what which how why who whom that were was are or has "
           "have can does did do from and be by as given question answer only based".split())


def words(s):
    return [w for w in re.findall(r"[a-z0-9]+",s.lower()) if w not in STOP]


def extract_question(s):
    """The frozen QA template repeats Question only after the editable context."""
    return s.rsplit("Question:", 1)[-1].split("Answer:", 1)[0]


def blocks(row, span):
    lo, hi = row["context_span"]
    if not 0 <= lo < hi < len(row["prompt"]) or span < 1:
        raise ValueError("Context boundary would edit the final query.")
    return [(i,min(i+span,hi)) for i in range(lo,hi,span)]


def rank_values(v):
    ordered = sorted(set(v))
    ranks = {score:i/max(1,len(ordered)-1) for i,score in enumerate(ordered)}
    return [ranks[s] for s in v]


def choose_spans(row, span, keep, method, tok=None, draft=None, uncertainty=.5):
    """Return low-importance spans. Preserve non-context rows unconditionally."""
    if not 0 < keep < 1:
        raise ValueError("Keep needs a mixed salient / non-salient partition.")
    spans = blocks(row, span)
    if method in ("bm25", "hybrid"):
        query = set(words(extract_question(tok.decode(row["prompt"][row["context_span"][1]:]))))
        docs = [Counter(words(tok.decode(row["prompt"][l:h]))) for l,h in spans]
        df = Counter(w for d in docs for w in d if w in query)
        length = [sum(d.values()) for d in docs]
        mean = max(1, sum(length)/len(docs))
        lexical = [sum(math.log(1+(len(docs)-df[w]+.5)/(df[w]+.5))*f*2.2/
                       (f+1.2*(.25+.75*k/mean)) for w in query if (f := d[w]) > 0)
                   for d,k in zip(docs,length,strict=True)]
    if method in ("draft", "hybrid"):
        if draft is None or draft["prompt_sha256"] != row["prompt_sha256"]:
            raise ValueError("Draft score provenance mismatch.")
        scores = draft["score"]
        if len(scores)!=len(row["prompt"]):
            raise ValueError("Draft score shape mismatch.")
        learned = [sum(sorted(scores[l:h],reverse=True)[:4])/min(4,h-l) for l,h in spans]
    if method == "bm25":
        values = lexical
    elif method == "draft":
        values = learned
    elif method == "hybrid":
        values = [(.5*(a+b)+uncertainty*abs(a-b)) for a,b in
                  zip(rank_values(lexical),rank_values(learned),strict=True)]
    elif method == "random":
        rng = random.Random(43773+row["branch_seed"])
        values = [rng.random() for _ in spans]
    elif method == "recency":
        values = list(range(len(spans)))
    else:
        raise ValueError("Unknown salience estimator.")
    nlow = round(len(spans)*(1-keep))
    low = sorted(spans[i] for i in sorted(range(len(spans)),key=lambda i:(values[i],i))[:nlow])
    return low, values
