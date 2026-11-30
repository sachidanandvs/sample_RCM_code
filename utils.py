"""Helper code for rcm_intake_demo.py: the OpenRouter call and the intake agent."""

import json
import os

import requests

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"


def call_llm(messages: list, api_key: str, model: str, json_mode: bool = False) -> str:
    """Send a chat request to OpenRouter and return the reply text."""
    api_key = api_key or os.environ.get("OPENROUTER_API_KEY", "")
    if not api_key:
        raise SystemExit(
            "No API key found. Paste it into OPENROUTER_API_KEY in rcm_intake_demo.py, "
            "or run: export OPENROUTER_API_KEY=sk-or-v1-..."
        )

    payload = {
        "model": model,
        "messages": messages,
        # GLM always reasons; "minimal" keeps it fast and cheap ("none" is rejected).
        "reasoning": {"effort": "minimal"},
    }
    if json_mode:
        # Ask the model to return a single valid JSON object.
        payload["response_format"] = {"type": "json_object"}

    response = requests.post(
        OPENROUTER_URL,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        json=payload,
        timeout=120,
    )
    if response.status_code != 200:
        raise RuntimeError(f"OpenRouter error {response.status_code}: {response.text}")

    return response.json()["choices"][0]["message"]["content"]


INTAKE_SYSTEM_PROMPT = """You are a medical front-desk intake agent for a clinic's
revenue cycle management (RCM) team. You read a transcript of a patient phone call
and extract the information needed to schedule an appointment and verify insurance.

Return ONLY a JSON object with exactly these keys:
{
  "patient": {
    "full_name": string,
    "first_name": string,
    "last_name": string,
    "sex": string,
    "age": integer,
    "date_of_birth": "YYYY-MM-DD"
  },
  "contact": {
    "phone": string,
    "email": string,
    "address": string
  },
  "clinical": {
    "chief_complaint": string,
    "symptoms": [string],
    "symptom_duration": string,
    "existing_conditions": [string],
    "current_medications": [string],
    "allergies": [string],
    "urgency": "routine" | "soon" | "urgent" | "emergency",
    "suggested_specialty": string
  },
  "insurance": {
    "provider": string,
    "plan_type": string,
    "member_id": string,
    "group_number": string
  },
  "appointment_preferences": {
    "preferred_days": [string],
    "preferred_time": string,
    "referring_provider": string
  },
  "missing_information": [string],
  "notes": string
}

Rules:
- Use null for any value that is not mentioned. Do not invent information.
- List anything a scheduler would still need to ask for in "missing_information".
- If the symptoms could be life-threatening right now, set urgency to "emergency"
  and say in "notes" that the patient should be directed to 911 / the ER.
"""


def intake_agent(transcript: str, api_key: str, model: str) -> dict:
    """Read a patient phone-call transcript and return structured intake JSON."""
    reply = call_llm(
        [
            {"role": "system", "content": INTAKE_SYSTEM_PROMPT},
            {"role": "user", "content": f"Phone call transcript:\n{transcript}"},
        ],
        api_key=api_key,
        model=model,
        json_mode=True,
    )
    # Some models wrap the JSON in ```json fences or add a sentence around it,
    # so keep only the part from the first "{" to the last "}".
    start, end = reply.find("{"), reply.rfind("}")
    if start == -1 or end == -1:
        raise ValueError(f"Model did not return JSON:\n{reply}")
    return json.loads(reply[start : end + 1])


def save_json(data: dict, path: str) -> None:
    with open(path, "w") as f:
        json.dump(data, f, indent=2)
    print(f"\nSaved to {path}")
