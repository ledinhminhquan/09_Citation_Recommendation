"""Citation-context parsing + query expansion.

* ``parse_context`` turns a raw request (a string with a ``[CITATION]``/``[CIT]``
  marker, or a dict) into the structured query fields SciLit uses —
  ``{local_context, citing_title, citing_abstract, marker_present}`` — masking the
  citation marker so the model cannot cheat off it and trimming to a local window.
* ``build_query_text`` assembles the text actually embedded/searched per mode
  (LOCAL = context [+ citing meta]; GLOBAL = citing title + abstract).
* ``expand_query`` adds abbreviation expansions + pseudo-relevance-feedback terms
  for the D3 coverage-gate "widen" branch.
"""

from __future__ import annotations

import re
from collections import Counter
from typing import Any, Dict, List, Union

from ..models.bm25 import tokenize

# in-text citation markers + the explicit placeholder a user types in the UI
_MARKER = re.compile(
    r"\[\s*CITATION\s*\]|\[\s*CITE\s*\]|\[\s*CIT\s*\]|"
    r"\[\s*\d+(?:\s*[,;-]\s*\d+)*\s*\]|"
    r"\([A-Z][A-Za-z.'-]+(?:\s+et\s+al\.?)?,?\s*\d{4}[a-z]?\)")

_ABBR = {
    "nlp": "natural language processing", "llm": "large language model",
    "ml": "machine learning", "cv": "computer vision", "ir": "information retrieval",
    "rl": "reinforcement learning", "qa": "question answering", "ner": "named entity recognition",
    "mt": "machine translation", "asr": "automatic speech recognition", "gan": "generative adversarial network",
    "rag": "retrieval augmented generation", "kg": "knowledge graph", "cnn": "convolutional neural network",
    "rnn": "recurrent neural network", "gnn": "graph neural network", "ssl": "self supervised learning",
    "ke": "knowledge extraction", "lm": "language model", "kge": "knowledge graph embedding",
}


def mask_marker(text: str, token: str = "[CIT]") -> str:
    return _MARKER.sub(token, text or "").strip()


def parse_context(raw: Union[str, Dict[str, Any]], *, local_chars: int = 240,
                  marker_token: str = "[CIT]") -> Dict[str, Any]:
    """Normalize a request into structured query fields."""
    if isinstance(raw, dict):
        context = str(raw.get("context") or raw.get("local_context") or "").strip()
        citing_title = str(raw.get("citing_title") or raw.get("title") or "").strip()
        citing_abstract = str(raw.get("citing_abstract") or raw.get("abstract") or "").strip()
    else:
        context, citing_title, citing_abstract = str(raw or "").strip(), "", ""

    marker_present = bool(_MARKER.search(context))
    masked = mask_marker(context, marker_token)
    # trim to a window centred on the marker (HAtten keeps ~200 chars around it)
    if marker_token in masked and len(masked) > local_chars:
        idx = masked.find(marker_token)
        half = local_chars // 2
        lo, hi = max(0, idx - half), min(len(masked), idx + half)
        masked = masked[lo:hi].strip()
    else:
        masked = masked[:local_chars].strip()
    return {"local_context": masked, "citing_title": citing_title,
            "citing_abstract": citing_abstract, "marker_present": marker_present,
            "context_words": len(masked.split())}


def build_query_text(parsed: Dict[str, Any], mode: str) -> str:
    """Assemble the retrieval query text per mode."""
    ctx = parsed.get("local_context", "")
    title = parsed.get("citing_title", "")
    abstract = parsed.get("citing_abstract", "")
    if mode == "global":
        parts = [title, abstract] if (title or abstract) else [ctx]
    else:  # local
        parts = [ctx, title, abstract]
    return re.sub(r"\s+", " ", " ".join(p for p in parts if p)).strip()


def expand_query(query: str, top_texts: List[str] = None, n_terms: int = 4) -> str:
    """Original query + abbreviation expansions + PRF terms from top candidates."""
    extra: List[str] = []
    for w in tokenize(query):
        if w in _ABBR:
            extra.append(_ABBR[w])
    if top_texts:
        qset = set(tokenize(query))
        counter: Counter = Counter()
        for t in top_texts[:3]:
            for tok in tokenize(t):
                if tok not in qset and len(tok) > 3:
                    counter[tok] += 1
        extra += [t for t, _ in counter.most_common(n_terms)]
    expanded = (query + " " + " ".join(dict.fromkeys(extra))).strip()
    return re.sub(r"\s+", " ", expanded)


__all__ = ["parse_context", "build_query_text", "expand_query", "mask_marker"]
