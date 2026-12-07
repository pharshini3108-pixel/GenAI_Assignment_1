import json
import os
import time
from typing import Literal
from google import genai
from pydantic import BaseModel, Field
from prompts import PAPER_PAIRS, build_zero_shot_prompt, build_few_shot_structured_prompt

if not os.environ.get("GEMINI_API_KEY"):
    raise ValueError("Please set the GEMINI_API_KEY environment variable before running.")

client = genai.Client()
MODEL_ID = "gemini-3.5-flash"


class ConflictResponse(BaseModel):
    conflicting_claim: str
    conflict_type: Literal[
        "contradictory_results",
        "methodological_disagreement",
        "replication_failure",
        "definition_scope_mismatch",
        "effect_size_disagreement",
        "outdated_information",
    ]
    explanation: str


def main():
    os.makedirs("outputs", exist_ok=True)
    strategies = {
        "zero_shot": build_zero_shot_prompt,
        "few_shot_structured": build_few_shot_structured_prompt,
    }

    for pair_id, pair_data in PAPER_PAIRS.items():
        for strategy_name, prompt_fn in strategies.items():
            prompt = prompt_fn(pair_data)
            print(f"Running {pair_id} with strategy '{strategy_name}'...")

            response = client.models.generate_content(
                model=MODEL_ID,
                contents=prompt,
                config={
                    "response_mime_type": "application/json",
                    "response_schema": ConflictResponse,
                    "temperature": 0.2,
                },
            )

            output_data = json.loads(response.text)
            output_path = os.path.join("outputs", f"{pair_id}_{strategy_name}.json")
            with open(output_path, "w", encoding="utf-8") as f:
                json.dump(output_data, f, indent=2)

            print(f"  Saved -> {output_path}")
            time.sleep(4)


if __name__ == "__main__":
    main()
