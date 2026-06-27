"""Optional LLM citation-reasoning brain (anthropic), with rule fallback.

Advisory only: consulted at D1 (mode hint) and the optional D6 (drafting a citing
sentence). Disabled by default; validates its own output and on any problem the
caller keeps the rule result. Default deployment makes zero paid API calls and is
fully deterministic. Never the source of a paper id — it only proposes a value
from a closed legal set or polishes phrasing over papers the rules already chose.
"""

from __future__ import annotations

import json
import os
import re
from typing import Dict, List, Optional

from ..config import AgentConfig
from ..logging_utils import get_logger

logger = get_logger(__name__)


class LLMBrain:
    def __init__(self, cfg: AgentConfig):
        self.cfg = cfg
        self._client = None
        self._tried = False

    def available(self) -> bool:
        return bool(self.cfg.llm_fallback_enabled and os.environ.get(self.cfg.llm_api_key_env))

    def _get_client(self):
        if self._tried:
            return self._client
        self._tried = True
        try:
            import anthropic
            key = os.environ.get(self.cfg.llm_api_key_env)
            self._client = anthropic.Anthropic(api_key=key) if key else None
        except Exception as exc:
            logger.info("anthropic client unavailable (%s)", exc)
            self._client = None
        return self._client

    def _complete(self, prompt: str, max_tokens: int = 300) -> Optional[str]:
        client = self._get_client()
        if client is None:
            return None
        try:
            msg = client.messages.create(model=self.cfg.llm_model, max_tokens=max_tokens,
                                         temperature=0.0, messages=[{"role": "user", "content": prompt}])
            return "".join(getattr(b, "text", "") for b in msg.content)
        except Exception as exc:
            logger.info("LLM call failed (%s)", exc)
            return None

    def route_mode(self, parsed: Dict) -> Optional[str]:
        """Propose 'local' or 'global' from the parsed query. None to keep the rule."""
        if not self.available():
            return None
        prompt = (
            "Classify a citation-recommendation query as LOCAL (a specific sentence/passage in a "
            "manuscript needs one citation) or GLOBAL (a whole paper needs its reference set).\n\n"
            f"local_context: {parsed.get('local_context','')!r}\n"
            f"citing_title: {parsed.get('citing_title','')!r}\n\n"
            'Reply with ONLY JSON: {"mode": "local"|"global"}.')
        text = self._complete(prompt, 80)
        if not text:
            return None
        m = re.search(r"\{.*\}", text, re.S)
        if m:
            try:
                mode = json.loads(m.group(0)).get("mode")
                if mode in ("local", "global"):
                    return mode
            except Exception:
                pass
        return None

    def draft_citation_sentence(self, context: str, papers: List[Dict]) -> Optional[str]:
        """Polish a citing sentence over the (already chosen) recommended papers. None to keep template."""
        if not self.available() or not papers:
            return None
        refs = "; ".join(f"{p.get('authors','?')} ({p.get('year','n.d.')}) — {p.get('title','')}"
                         for p in papers[:3])
        prompt = (
            "Draft ONE natural citing sentence for the [CIT] slot in the context, citing the given "
            "papers in (Author, Year) style. Do not invent papers or claims.\n\n"
            f"context: {context!r}\npapers: {refs}\n\nReply with ONLY the sentence.")
        text = self._complete(prompt, 160)
        return text.strip() if text else None


__all__ = ["LLMBrain"]
