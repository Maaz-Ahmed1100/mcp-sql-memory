"""
extractor.py
==================================================================
Module 2: Extraction Engine for the Self-Hosted Dynamic Memory Server
==================================================================

Purpose
-------
This module turns unstructured chat text into structured knowledge
graph facts (Subject -> Predicate -> Object triples) and persists
them via Module 1 (`db_manager.upsert_relation`).

It deliberately knows NOTHING about SQL -- its only responsibilities
are:
    1. Prompt an LLM to extract facts as strict JSON.
    2. Defensively validate/parse that JSON (LLMs occasionally
       misbehave even under JSON mode).
    3. Hand each extracted fact to the database layer, one at a time,
       so a single malformed fact can never abort the rest of the
       batch.
"""

import os
import json
import logging
from typing import List, Dict, Any, Optional

from openai import OpenAI

import db_manager  # Module 1

logger = logging.getLogger("memory_server.extractor")
logging.basicConfig(level=logging.INFO)


# ----------------------------------------------------------------------
# LLM configuration
# ----------------------------------------------------------------------
# Model is configurable via env var so it can be swapped without a
# code change. Reads OPENAI_API_KEY from the environment automatically
# via the OpenAI() client constructor.
EXTRACTION_MODEL = os.getenv("MEMORY_EXTRACTION_MODEL", "gpt-4o-mini")

# Facts below this confidence are dropped even if the model emits them
# -- the prompt instructs the model not to emit them at all, but this
# is a belt-and-suspenders backstop.
MIN_CONFIDENCE = 0.5


# ----------------------------------------------------------------------
# System prompt
# ----------------------------------------------------------------------
# This prompt is the single most important piece of this module. It is
# written to resist the two most common failure modes of LLM-based
# extraction:
#   (a) hallucinating facts that were not actually stated
#   (b) returning malformed / free-text output instead of strict JSON
EXTRACTION_SYSTEM_PROMPT = """You are a precise Knowledge Graph fact-extraction engine.

Your ONLY job is to read a piece of user chat text and extract explicit,
factual Subject-Predicate-Object triples that the text directly states or
strongly implies. You are feeding a long-term memory database, so accuracy
and conservatism matter far more than coverage.

## RULES

1. Extract ONLY facts that are explicitly stated or unambiguously implied.
   NEVER invent, assume, or infer facts that are not grounded in the text.
2. If the text contains no extractable facts, return an empty "facts" array.
   Do not force an extraction just to produce output.
3. When the speaker refers to themselves ("I", "my", "me"), use the literal
   string "User" as the subject. Do not guess a proper name unless one is
   explicitly given in the text.
4. Predicates must be short, stable, UPPER_SNAKE_CASE relationship types,
   e.g. USES_LANGUAGE, PREFERS, WORKS_AT, LOCATED_IN, HAS_ROLE, LIKES,
   DISLIKES, OWNS, IS_ALLERGIC_TO. Reuse common predicates instead of
   inventing new synonyms for the same relationship.
5. Each fact should represent the CURRENT/latest state described in the
   text. If the text describes a change ("I used to use React but now I
   use Python"), extract ONLY the new fact (User -> USES_LANGUAGE -> Python).
   The database layer automatically retires the old fact -- you must not
   emit any kind of "delete" or "old value" instruction yourself.
6. Assign a "confidence" score between 0.0 and 1.0 reflecting how directly
   the text supports the fact: 1.0 = stated verbatim, 0.6-0.8 = strongly
   implied. If your confidence would be below 0.5, omit the fact entirely.
7. Output STRICT JSON and NOTHING ELSE. No markdown fences, no commentary,
   no preamble, no trailing explanation -- the response body must be
   valid JSON on its own.

## OUTPUT SCHEMA
Respond with a single JSON object of exactly this shape:

{
  "facts": [
    {
      "subject": "string",
      "subject_type": "string | null",
      "predicate": "UPPER_SNAKE_CASE string",
      "object": "string",
      "object_type": "string | null",
      "confidence": 0.0
    }
  ]
}

## EXAMPLES

Input: "I've switched from React to Python for my backend work."
Output:
{"facts": [{"subject": "User", "subject_type": "Person", "predicate": "USES_LANGUAGE", "object": "Python", "object_type": "Technology", "confidence": 1.0}]}

Input: "I think it might rain later, not sure though."
Output:
{"facts": []}

Input: "My name is Sarah and I work at Acme Corp as a data engineer."
Output:
{"facts": [
  {"subject": "Sarah", "subject_type": "Person", "predicate": "WORKS_AT", "object": "Acme Corp", "object_type": "Organization", "confidence": 1.0},
  {"subject": "Sarah", "subject_type": "Person", "predicate": "HAS_ROLE", "object": "Data Engineer", "object_type": "JobTitle", "confidence": 1.0}
]}
"""


class MemoryProcessor:
    """
    Orchestrates the full pipeline: raw text -> LLM extraction ->
    validated facts -> persisted knowledge graph relations.
    """

    def __init__(self, openai_client: Optional[OpenAI] = None, model: str = EXTRACTION_MODEL):
        # Dependency injection of the client is supported for testing
        # (pass a mock/stub); otherwise a real client is built from the
        # OPENAI_API_KEY environment variable.
        self.client = openai_client or OpenAI()
        self.model = model

    # ------------------------------------------------------------------
    # Step 1: LLM call
    # ------------------------------------------------------------------
    def _extract_facts(self, text: str) -> List[Dict[str, Any]]:
        """
        Calls the LLM with the extraction system prompt and returns a
        list of raw fact dicts. Returns an empty list on any failure
        (API error, empty response, JSON parse error) rather than
        raising -- extraction failures should degrade gracefully, not
        take down the calling agent.
        """
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                temperature=0,  # deterministic extraction, not creative writing
                response_format={"type": "json_object"},
                messages=[
                    {"role": "system", "content": EXTRACTION_SYSTEM_PROMPT},
                    {"role": "user", "content": text},
                ],
            )
        except Exception as exc:
            logger.error(f"LLM extraction call failed: {exc}")
            return []

        raw_content = response.choices[0].message.content
        if not raw_content:
            logger.warning("LLM returned empty content during extraction.")
            return []

        try:
            parsed = json.loads(raw_content)
        except json.JSONDecodeError:
            logger.error(f"LLM returned non-JSON content, discarding: {raw_content[:200]}")
            return []

        facts = parsed.get("facts", [])
        if not isinstance(facts, list):
            logger.error("LLM JSON did not contain a 'facts' list; discarding.")
            return []

        return facts

    # ------------------------------------------------------------------
    # Step 2: per-fact validation
    # ------------------------------------------------------------------
    @staticmethod
    def _is_valid_fact(fact: Dict[str, Any]) -> bool:
        """
        Defensive schema check on a single extracted fact before it
        ever touches the database. LLMs occasionally omit fields or
        return the wrong types even under JSON mode.
        """
        required_keys = ("subject", "predicate", "object")
        if not all(
            key in fact and isinstance(fact[key], str) and fact[key].strip()
            for key in required_keys
        ):
            return False

        confidence = fact.get("confidence", 1.0)
        if not isinstance(confidence, (int, float)):
            return False
        if not (0.0 <= float(confidence) <= 1.0):
            return False

        return float(confidence) >= MIN_CONFIDENCE

    # ------------------------------------------------------------------
    # Step 3: public entry point
    # ------------------------------------------------------------------
    def process_message(self, text: str, tenant: str, project: str, user: str) -> Dict[str, Any]:
        """
        Full pipeline: extract facts from `text` and persist each one
        via db_manager.upsert_relation, scoped to (tenant, project, user).

        Returns a summary dict:
            {
                "extracted": int,   # total facts returned by the LLM
                "persisted": int,   # facts that passed validation and were written
                "skipped": int,     # facts dropped by validation or a DB error
                "relation_ids": [int, ...],
            }

        A single bad fact (fails validation, or throws a DB error) is
        logged and skipped -- it never aborts the rest of the batch.
        """
        raw_facts = self._extract_facts(text)

        persisted_ids: List[int] = []
        skipped = 0

        for fact in raw_facts:
            if not self._is_valid_fact(fact):
                logger.warning(f"Skipping malformed/low-confidence fact: {fact}")
                skipped += 1
                continue

            try:
                relation_id = db_manager.upsert_relation(
                    tenant=tenant,
                    project=project,
                    user=user,
                    subject_name=fact["subject"],
                    predicate=fact["predicate"],
                    object_name=fact["object"],
                    subject_type=fact.get("subject_type"),
                    object_type=fact.get("object_type"),
                    confidence=float(fact.get("confidence", 1.0)),
                    source_text=text,
                )
                persisted_ids.append(relation_id)
            except Exception as exc:
                # A DB-level failure on one fact (e.g. a transient
                # connection blip) should not lose the rest of the batch.
                logger.error(f"Failed to persist fact {fact}: {exc}")
                skipped += 1

        summary = {
            "extracted": len(raw_facts),
            "persisted": len(persisted_ids),
            "skipped": skipped,
            "relation_ids": persisted_ids,
        }
        logger.info(f"process_message summary for {tenant}/{project}/{user}: {summary}")
        return summary


# ----------------------------------------------------------------------
# Manual smoke test (only runs when this file is executed directly)
# ----------------------------------------------------------------------
if __name__ == "__main__":
    db_manager.initialize_database()

    processor = MemoryProcessor()
    result = processor.process_message(
        text="I've switched from React to Python for my backend work. I work at Acme Corp.",
        tenant="acme_corp",
        project="internal_bot",
        user="user_42",
    )
    print(result)
