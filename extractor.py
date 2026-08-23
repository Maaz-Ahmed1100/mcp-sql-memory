import os
import json
import logging
from typing import List, Dict, Any, Optional, Tuple

from openai import OpenAI

import db_manager

# load environment variables from env file
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    env_path = os.path.join(os.path.dirname(__file__), ".env")
    if os.path.exists(env_path):
        with open(env_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    k, v = line.split("=", 1)
                    os.environ.setdefault(k.strip(), v.strip().strip("'\""))

# setup logging
logger = logging.getLogger("memory_server.extractor")
logging.basicConfig(level=logging.INFO)

# determine default model based on available api key
if os.getenv("GROQ_API_KEY"):
    DEFAULT_MODEL = "groq/compound-mini"
else:
    DEFAULT_MODEL = "gpt-4o-mini"

EXTRACTION_MODEL = os.getenv("MEMORY_EXTRACTION_MODEL", DEFAULT_MODEL)
MIN_CONFIDENCE = 0.5

# system prompt for extracting facts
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
    # orchestrates extraction and saving facts
    def __init__(self, openai_client: Optional[OpenAI] = None, model: Optional[str] = None):
        # configure client with groq or openai
        if openai_client:
            self.client = openai_client
        elif os.getenv("GROQ_API_KEY"):
            self.client = OpenAI(
                api_key=os.getenv("GROQ_API_KEY"),
                base_url=os.getenv("GROQ_BASE_URL", "https://api.groq.com/openai/v1"),
            )
        else:
            self.client = OpenAI()

        self.model = model or EXTRACTION_MODEL

    # call llm to get facts
    def _extract_facts(self, text: str) -> Tuple[List[Dict[str, Any]], Optional[str]]:
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                temperature=0,
                response_format={"type": "json_object"},
                messages=[
                    {"role": "system", "content": EXTRACTION_SYSTEM_PROMPT},
                    {"role": "user", "content": text},
                ],
            )
        except Exception as exc:
            err_msg = str(exc)
            logger.error(f"LLM extraction call failed {err_msg}")
            return [], err_msg

        raw_content = response.choices[0].message.content
        if not raw_content:
            logger.warning("LLM returned empty content during extraction")
            return [], "Empty response from LLM"

        try:
            parsed = json.loads(raw_content)
        except json.JSONDecodeError:
            logger.error(f"LLM returned non JSON content {raw_content[:200]}")
            return [], "Malformed JSON from LLM"

        facts = parsed.get("facts", [])
        if not isinstance(facts, list):
            logger.error("LLM JSON did not contain a facts list")
            return [], "Response missing facts list"

        return facts, None

    # validate single fact
    @staticmethod
    def _is_valid_fact(fact: Dict[str, Any]) -> bool:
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

    # extract and save facts from message
    def process_message(self, text: str, tenant: str, project: str, user: str) -> Dict[str, Any]:
        raw_facts, error_msg = self._extract_facts(text)

        persisted_ids: List[int] = []
        skipped = 0

        for fact in raw_facts:
            if not self._is_valid_fact(fact):
                logger.warning(f"Skipping malformed or low confidence fact {fact}")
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
                logger.error(f"Failed to persist fact {fact} {exc}")
                skipped += 1

        summary = {
            "extracted": len(raw_facts),
            "persisted": len(persisted_ids),
            "skipped": skipped,
            "relation_ids": persisted_ids,
            "error": error_msg,
        }
        logger.info(f"process_message summary for {tenant} {project} {user} {summary}")
        return summary


if __name__ == "__main__":
    db_manager.initialize_database()

    processor = MemoryProcessor()
    result = processor.process_message(
        text="I've switched from React to Python for my backend work. I work at Acme Corp.",
        tenant="acme_corp",
        project="internal_bot",
        user="user_42",
    )
    print("Test result:", result)
