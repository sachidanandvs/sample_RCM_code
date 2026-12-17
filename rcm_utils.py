"""
rcm_utils.py: all the code behind the notebook "AI agents in Revenue Cycle Management".

Course participants never need to open this file. The notebook only calls the
functions listed in __all__ below, and each one does one whole job:

    setup_api_key()                          connect to OpenAI
    ask_ai("question")                       ask the AI anything
    fill_intake_form_from_phone_call(call)   one agent: phone call -> intake form
    show_sample_patient("Maria Gonzalez")    read a sample patient's call and visit note
    show_rcm_pipeline()                      draw the chain of agents
    run_rcm_pipeline("Robert Miller")        run every agent, one after another
    run_rcm_pipeline(..., remove=[...])      run it with some agents taken out
    open_rcm_pipeline_playground()           tick boxes to add / remove agents, click Run
    create_my_own_agent(name, job)           add a new agent written in plain English
    reset_rcm_pipeline()                     remove the agents you created
    open_rcm_chat_assistant()                a ChatGPT-style chat page about the clinic's claims

How removing an agent works
---------------------------
The agents share one "case file" (a folder of documents). Each agent reads some
sections of the file and writes one new section. If the agent that writes a
section is removed, that section stays empty: the next agents are told
"NOT AVAILABLE" and must leave those fields blank instead of guessing. So the
pipeline never crashes; the gap travels down the chain and the Claim Auditor
Agent at the end shows what it cost (a claim that will be denied, for example).

Model: OpenAI gpt-6-luna (the cheapest), through the Responses API.
All patients, insurers and rules here are fictional and for teaching only.
"""

import functools
import getpass
import html
import json
import os
import time

import requests
from IPython.display import HTML, display

__all__ = [
    "setup_api_key",
    "ask_ai",
    "fill_intake_form_from_phone_call",
    "show_sample_patient",
    "show_rcm_pipeline",
    "run_rcm_pipeline",
    "open_rcm_pipeline_playground",
    "create_my_own_agent",
    "reset_rcm_pipeline",
    "open_rcm_chat_assistant",
]

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------
MODEL = "gpt-6-luna"
REASONING_EFFORT = "low"
PRICE_PER_MILLION_TOKENS = {"input": 0.10, "output": 0.50}  # US dollars, gpt-6-luna
API_URL = "https://api.openai.com/v1/responses"
KEY_NAME = "OPENAI_API_KEY"

_session = {"cost": 0.0, "history": []}


# ---------------------------------------------------------------------------
# Friendly errors: participants see one clear sentence, not a traceback
# ---------------------------------------------------------------------------
class _FriendlyError(Exception):
    pass


def _show(html_text):
    display(HTML(html_text))


def _error_box(message):
    return (
        '<div style="background:#fff0f0;color:#82071e;border:1px solid #ff8182;'
        'border-radius:8px;padding:10px 14px;font-family:sans-serif;font-size:14px">'
        f"❌ {html.escape(str(message))}</div>"
    )


def _friendly(func):
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        try:
            return func(*args, **kwargs)
        except _FriendlyError as err:
            _show(_error_box(err))

    return wrapper


# ---------------------------------------------------------------------------
# Talking to the model
# ---------------------------------------------------------------------------
def _explain_api_error(response):
    try:
        error = response.json().get("error") or {}
    except ValueError:
        error = {}
    code = error.get("code") or ""
    message = error.get("message") or response.text[:300]
    if response.status_code == 401:
        return "OpenAI did not accept this API key. Run setup_api_key() again with a valid key."
    if code == "insufficient_quota":
        return "This OpenAI account has run out of credit. Add credit or use another key."
    if response.status_code == 404 or code == "model_not_found":
        return f"This API key cannot use the model {MODEL}. Ask your instructor for a key that can."
    return f"OpenAI returned error {response.status_code}: {message}"


def _post_responses(body):
    """One request to OpenAI's Responses API, with retries. Returns (response data, cost)."""
    key = os.environ.get(KEY_NAME, "").strip()
    if not key:
        raise _FriendlyError("There is no API key yet. Run setup_api_key() first.")
    for attempt in range(3):
        try:
            response = requests.post(
                API_URL, headers={"Authorization": f"Bearer {key}"}, json=body, timeout=180
            )
        except requests.RequestException as err:
            if attempt == 2:
                raise _FriendlyError(
                    f"Could not reach OpenAI ({type(err).__name__}). "
                    "Check the internet connection and try again."
                )
            time.sleep(3)
            continue
        if response.status_code == 200:
            break
        busy = response.status_code in (429, 500, 502, 503, 504)
        out_of_credit = "insufficient_quota" in response.text
        if busy and not out_of_credit and attempt < 2:
            time.sleep(5 * (attempt + 1))
            continue
        raise _FriendlyError(_explain_api_error(response))

    data = response.json()
    usage = data.get("usage") or {}
    cost = (
        usage.get("input_tokens", 0) * PRICE_PER_MILLION_TOKENS["input"]
        + usage.get("output_tokens", 0) * PRICE_PER_MILLION_TOKENS["output"]
    ) / 1_000_000
    _session["cost"] += cost
    return data, cost


def _output_text(data):
    return "".join(
        part.get("text", "")
        for item in data.get("output", [])
        if item.get("type") == "message"
        for part in item.get("content", [])
        if part.get("type") == "output_text"
    )


def _call_model(instructions, message, want_json=False):
    """Send one request to the model. Returns (reply text, cost in dollars)."""
    body = {
        "model": MODEL,
        "instructions": instructions,
        "input": message,
        "reasoning": {"effort": REASONING_EFFORT},
    }
    if want_json:
        # OpenAI's JSON mode needs the word "JSON" in the message itself.
        body["input"] = f"{message}\n\nReply with one JSON object."
        body["text"] = {"format": {"type": "json_object"}}
    data, cost = _post_responses(body)
    return _output_text(data), cost


def _money(dollars):
    return "under $0.0001" if dollars < 0.0001 else f"${dollars:.4f}"


def _parse_json(reply):
    start, end = reply.find("{"), reply.rfind("}")
    if start == -1 or end == -1:
        raise _FriendlyError("The AI did not return a form this time. Please run the cell again.")
    try:
        return json.loads(reply[start : end + 1])
    except json.JSONDecodeError:
        raise _FriendlyError("The AI returned a broken form this time. Please run the cell again.")


# ---------------------------------------------------------------------------
# Step 1: API key
# ---------------------------------------------------------------------------
def _key_from_colab_secrets():
    try:
        from google.colab import userdata  # only exists inside Google Colab

        return (userdata.get(KEY_NAME) or "").strip()
    except Exception:
        return ""


@_friendly
def setup_api_key(api_key=None):
    """Find the OpenAI API key, check that it works, and remember it for this session.

    Looks in this order: the key passed in, Colab secrets, the OPENAI_API_KEY
    environment variable, and finally asks you to paste it (hidden while typing).
    """
    candidates = [
        ((api_key or "").strip(), "the key you passed in"),
        (_key_from_colab_secrets(), "Colab secrets"),
        (os.environ.get(KEY_NAME, "").strip(), f"the {KEY_NAME} environment variable"),
    ]
    key, source = next(((k, s) for k, s in candidates if k), ("", ""))
    if not key:
        key = getpass.getpass("Paste your OpenAI API key and press Enter (it stays hidden): ").strip()
        source = "the key you pasted"
    if not key:
        raise _FriendlyError("No API key was given.")

    # Free check (uses no tokens): can this key see the model?
    try:
        response = requests.get(
            f"https://api.openai.com/v1/models/{MODEL}",
            headers={"Authorization": f"Bearer {key}"},
            timeout=30,
        )
    except requests.RequestException as err:
        raise _FriendlyError(f"Could not reach OpenAI to check the key ({type(err).__name__}).")
    if response.status_code != 200:
        raise _FriendlyError(_explain_api_error(response))

    os.environ[KEY_NAME] = key
    _show(
        '<div style="background:#effff3;color:#116329;border:1px solid #4ac26b;border-radius:8px;'
        'padding:10px 14px;font-family:sans-serif;font-size:14px">'
        f"✅ API key is set up (taken from {html.escape(source)}). "
        f"Every agent in this notebook uses the model <b>{MODEL}</b>.</div>"
    )


# ---------------------------------------------------------------------------
# Step 2: hello world
# ---------------------------------------------------------------------------
@_friendly
def ask_ai(question):
    """Ask the AI model one question and show its answer."""
    reply, cost = _call_model(
        "You are a helpful assistant. Answer in clear, plain language.", question
    )
    _show(
        _card(
            "💬 You asked",
            f'<div style="margin-bottom:10px">{html.escape(question)}</div>'
            f'<div style="font-weight:600;margin-bottom:4px">🤖 The AI answered</div>'
            f'<div style="white-space:pre-wrap">{html.escape(reply.strip())}</div>',
            footer=f"cost {_money(cost)}",
        )
    )


# ---------------------------------------------------------------------------
# Sample patients (fictional)
# ---------------------------------------------------------------------------
SAMPLE_PATIENTS = {
    "Robert Miller": {
        "phone_call": """
Hi, yes, good morning, um, I'm calling because I'd like to see a doctor as soon
as possible. My name is Robert James Miller, that's Miller with two L's. I'm a
male, I'm 59 years old, my birthday is March 14th, 1967. So for the past two
weeks or so I've been having this tightness in my chest, mostly when I climb
the stairs or walk the dog, and sometimes I get short of breath and a bit
dizzy. It usually goes away after I rest for a few minutes. I already have high
blood pressure and type 2 diabetes, I take lisinopril and metformin every day.
Oh, and I'm allergic to penicillin, I get hives. My insurance is Blue Cross
Blue Shield, PPO plan, member ID is XYZ123456789, group number 45021. You can
reach me on my cell at 217-555-0143, or email bob.miller58@example.com. I'd
prefer a morning appointment if possible, maybe Tuesday or Thursday, because I
work afternoons. My primary care doctor is Dr. Susan Patel, she's the one who
told me I should call a cardiologist. My address is 412 West Green Street,
Urbana, Illinois 61801. Thank you.
""",
        "visit_note": """
VISIT NOTE - Prairie Heart Clinic, Cardiology
Date of service: 2026-12-08        Provider: Alan Reyes, MD (cardiology)
Patient: Robert James Miller, DOB 1967-03-14. New patient, referred by Dr. Susan Patel (primary care).

Reason for visit: chest tightness on exertion for 2 weeks, with shortness of breath
and light-headedness, relieved by rest.
History: high blood pressure, type 2 diabetes without complications.
Medications: lisinopril 20 mg daily, metformin 1000 mg twice daily. Allergy: penicillin (hives).
Exam: BP 148/92, HR 84, lungs clear, no murmur, no leg swelling.
Performed today: 12-lead ECG with interpretation and report - normal sinus rhythm,
no acute ST changes.

Assessment:
1. Chest pain on exertion (cause not yet confirmed; angina is possible)
2. Shortness of breath on exertion
3. Dizziness
4. Essential hypertension, above goal
5. Type 2 diabetes mellitus without complications
Plan: start aspirin 81 mg daily. Exercise stress test and echocardiogram ORDERED for a
later date (not performed today; prior authorization to be requested from the insurer).
Visit level: new patient, moderate complexity medical decision making, 45 minutes.
""",
    },
    "Maria Gonzalez": {
        "phone_call": """
Hello, my name is Maria Gonzalez, G-O-N-Z-A-L-E-Z. I'm 35, I was born on July
22nd, 1991. About three weeks ago I twisted my right knee playing soccer, and it's
still swollen, and sometimes it kind of locks when I walk down the stairs. A friend
told me Dr. Hoffman, the orthopedic doctor, is really good, so I'd like to see her.
I have Aetna, the HMO plan, my member ID is AET55501234. I don't know my group
number, I don't think it's on my card. My regular doctor is Dr. Kevin Brooks, but I
haven't talked to him about the knee. I'm not allergic to anything, and I just take
ibuprofen sometimes for the pain. My phone is 217-555-0177 and my email is
maria.g@example.com. Monday or Wednesday mornings work best for me.
""",
        "visit_note": """
VISIT NOTE - Champaign Orthopedics
Date of service: 2026-12-09        Provider: Lisa Hoffman, MD (orthopedic surgery)
Patient: Maria Gonzalez, DOB 1991-07-22. New patient, self-referred
(no referral from her primary care doctor was received).

Reason for visit: right knee pain and swelling for 3 weeks after a twisting injury
playing soccer; occasional locking.
Exam: right knee effusion, tenderness along the medial joint line, positive McMurray test.
Performed today: X-ray of the right knee, 3 views - no fracture, no dislocation.

Assessment: tear of the medial meniscus of the right knee, current injury, initial encounter.
Plan: knee brace, ice, ibuprofen as needed. MRI of the right knee ORDERED for a later
date (not performed today). Follow-up in 2 weeks.
Visit level: new patient, low complexity medical decision making, 30 minutes.
""",
    },
    "Linda Chen": {
        "phone_call": """
Hi, good afternoon. This is Linda Chen, that's C-H-E-N. I'm 71, born May 2nd,
1955. I'd like to book my yearly wellness check-up with Dr. Nair. My last one was
in early November last year, so it should be time again. I'm on Medicare, but I'm
sorry, I don't have my card in front of me right now. Nothing new is bothering me,
I just take amlodipine for my blood pressure. You can call me back at 217-555-0198,
and any weekday afternoon is fine. I live at 88 Oak Street, Champaign, Illinois
61820. Thank you, dear.
""",
        "visit_note": """
VISIT NOTE - Green Street Internal Medicine
Date of service: 2026-12-10        Provider: Priya Nair, MD (internal medicine)
Patient: Linda Chen, DOB 1955-05-02. Established patient.

Reason for visit: Medicare Annual Wellness Visit, subsequent (previous one 2025-11-03).
Completed today: health risk assessment, review of medications and risk factors,
cognitive screening (normal), depression screening (negative), fall-risk review,
updated written personalized prevention plan and screening schedule.
Vitals: BP 132/80, BMI 24.1. Blood pressure controlled on amlodipine 5 mg daily.

Assessment: 1. Annual wellness visit. 2. Essential hypertension, controlled.
No other services performed today.
""",
    },
}

PAYER_RULES = """
FICTIONAL INSURANCE RULES AND MEMBER LIST - for this class exercise only, not real payer policy.

=== MEMBER LIST (what the insurers have on file) ===
- Blue Cross Blue Shield PPO | member ID XYZ123456789 | group 45021 | Robert James Miller |
  DOB 1967-03-14 | coverage ACTIVE
- Aetna HMO | member ID AET55501234 | group 77310 | Maria Gonzalez | DOB 1991-07-22 |
  coverage ACTIVE | primary care doctor on file: Dr. Kevin Brooks | referrals on file: NONE
- Medicare Part B | member ID (MBI) 3XR7AB2CD45 | no group number | Linda Chen |
  DOB 1955-05-02 | coverage ACTIVE | last Annual Wellness Visit paid: 2025-11-03

=== Blue Cross Blue Shield - PPO ===
- Specialist visits covered, $50 copay, no referral needed.
- Prior authorization REQUIRED before: echocardiogram (CPT 93306), exercise stress test
  (CPT 93015), any MRI. An office ECG (CPT 93000) needs no prior authorization.
- Claims must show the member ID and the group number.

=== Aetna - HMO ===
- Specialist visits are covered ONLY with a referral from the primary care doctor on file.
  Without a referral on file, the whole specialist claim is denied.
- Specialist copay $40.
- X-rays (for example CPT 73562) need no prior authorization. MRI requires prior authorization.
- Claims must show the member ID and the group number.

=== Medicare Part B ===
- Annual Wellness Visit, subsequent (HCPCS G0439): covered once every 12 months, $0 copay.
  Denied if the previous paid Annual Wellness Visit was less than 12 months before.
- Claims must show the Medicare member ID (MBI). Medicare has no group number.

=== All insurers ===
- Patient name and date of birth on the claim must match the member list.
- A claim without a member ID is rejected outright.
- Every procedure code must be linked to at least one diagnosis code that justifies it.
"""

# Labels for every section of the case file, in the order they appear.
_SECTION_LABELS = {
    "payer_rules": "Insurance rules & member list",
    "phone_call": "Patient phone call",
    "visit_note": "Doctor's visit note",
    "intake_form": "Patient intake form",
    "eligibility_check": "Insurance eligibility check",
    "billing_codes": "Billing codes",
    "claim_form": "Insurance claim form",
    "audit_report": "Claim audit report",
}
_DOCUMENTS = ("payer_rules", "phone_call", "visit_note")


# ---------------------------------------------------------------------------
# The agents. An agent = a name, plain-English instructions, what it reads,
# and the one section of the case file it writes.
# ---------------------------------------------------------------------------
_SHARED_RULES = """

Rules for every agent in this pipeline:
- An input marked NOT AVAILABLE was never produced. Do NOT guess or invent that
  information: leave the fields that depend on it null.
- Put anything you could not do, or anything that looks wrong, in the "problems"
  list (short plain-English sentences). Use an empty list if there is nothing.
- Reply with ONE JSON object and nothing else.
"""

_BUILT_IN_AGENTS = [
    {
        "name": "Patient Intake Agent",
        "icon": "📞",
        "job": "Listens to the patient's phone call and fills in the intake form.",
        "reads": ["phone_call"],
        "writes": "intake_form",
        "instructions": """You are the Patient Intake Agent at a clinic's front desk, part of the
revenue cycle management (RCM) team. You read the transcript of a patient's phone call and
fill in the intake form needed to book an appointment and verify insurance.

Return ONLY a JSON object with exactly these keys:
{
  "patient": {"full_name": string, "first_name": string, "last_name": string,
              "sex": string, "age": integer, "date_of_birth": "YYYY-MM-DD"},
  "contact": {"phone": string, "email": string, "address": string},
  "clinical": {"chief_complaint": string, "symptoms": [string], "symptom_duration": string,
               "existing_conditions": [string], "current_medications": [string],
               "allergies": [string],
               "urgency": "routine" | "soon" | "urgent" | "emergency",
               "suggested_specialty": string},
  "insurance": {"provider": string, "plan_type": string, "member_id": string,
                "group_number": string},
  "appointment_preferences": {"preferred_days": [string], "preferred_time": string,
                              "referring_provider": string},
  "missing_information": [string],
  "notes": string,
  "problems": [string]
}

Rules:
- Use null for any value that is not mentioned. Do not invent information.
- List anything a scheduler would still need to ask for in "missing_information".
- If the symptoms could be life-threatening right now, set urgency to "emergency" and say
  in "notes" that the patient should be sent to 911 / the emergency room.""",
    },
    {
        "name": "Insurance Eligibility Agent",
        "icon": "🛡️",
        "job": "Checks the insurance: is the plan active, do the details match, "
        "is a referral or prior authorization needed?",
        "reads": ["intake_form", "payer_rules"],
        "writes": "eligibility_check",
        "instructions": """You are the Insurance Eligibility Agent in a clinic's revenue cycle
management (RCM) team. You compare the patient's intake form with the insurers' member list
and rules.

Check:
1. Is the patient on the member list with active coverage? (Search by name and date of birth
   if the member ID is missing.)
2. Do name, date of birth, member ID and group number on the intake form match the member
   record? List every mismatch or missing item.
3. What does a specialist visit cost the patient (copay)?
4. Does the plan require a referral? If yes, is one on file?
5. Which services need prior authorization on this plan?

Return ONLY a JSON object with exactly these keys:
{
  "status": "VERIFIED" | "PROBLEM FOUND" | "COULD NOT CHECK",
  "insurance_company": string,
  "plan_type": string,
  "member_found": true | false | null,
  "coverage_active": true | false | null,
  "member_id_on_record": string,
  "group_number_on_record": string,
  "details_match_member_record": true | false | null,
  "specialist_copay": string,
  "referral_required": true | false | null,
  "referral_on_file": true | false | null,
  "services_needing_prior_authorization": [string],
  "problems": [string]
}""",
    },
    {
        "name": "Medical Coding Agent",
        "icon": "🩺",
        "job": "Reads the doctor's visit note and picks the billing codes "
        "(ICD-10 diagnoses, CPT/HCPCS procedures).",
        "reads": ["visit_note"],
        "writes": "billing_codes",
        "instructions": """You are the Medical Coding Agent in a clinic's revenue cycle
management (RCM) team. You read the doctor's visit note and choose the billing codes for
THIS visit.

- Diagnosis codes: ICD-10-CM, the most specific code the note supports. Do not code a
  condition the doctor calls possible or not yet confirmed; code the symptoms instead.
- Procedure codes: CPT or HCPCS, ONLY for services performed during this visit (not tests
  ordered for a later date). Include the office visit (evaluation and management) code.
- Link every procedure code to the diagnosis code(s) that justify it.

Return ONLY a JSON object with exactly these keys:
{
  "date_of_service": "YYYY-MM-DD",
  "rendering_provider": string,
  "diagnosis_codes": [{"code": string, "description": string, "reason": string}],
  "procedure_codes": [{"code": string, "description": string,
                       "linked_diagnosis_codes": [string], "reason": string}],
  "problems": [string]
}""",
    },
    {
        "name": "Claim Builder Agent",
        "icon": "🧾",
        "job": "Fills in the insurance claim form from the intake form, the eligibility "
        "check and the billing codes.",
        "reads": ["intake_form", "eligibility_check", "billing_codes"],
        "writes": "claim_form",
        "instructions": """You are the Claim Builder Agent in a clinic's revenue cycle
management (RCM) team. You fill in the insurance claim form (similar to the CMS-1500) for
this visit.

- Copy information ONLY from your inputs. Patient details come from the intake form.
  Member ID and group number come from the intake form; if missing there, use the values
  on record from the eligibility check. Codes, date of service and rendering provider come
  from the billing codes.
- You are not a coder: never create diagnosis or procedure codes yourself.
- If an input is NOT AVAILABLE, leave every field that comes from it null and list those
  fields in "blank_fields".

Return ONLY a JSON object with exactly these keys:
{
  "patient_name": string, "date_of_birth": "YYYY-MM-DD", "sex": string,
  "address": string, "phone": string,
  "insurance_company": string, "plan_type": string, "member_id": string,
  "group_number": string,
  "referring_provider": string, "rendering_provider": string,
  "date_of_service": "YYYY-MM-DD",
  "diagnosis_codes": [string],
  "service_lines": [{"procedure_code": string, "description": string,
                     "diagnosis_codes": [string], "units": integer}],
  "prior_authorization_number": string,
  "blank_fields": [string],
  "problems": [string]
}""",
    },
    {
        "name": "Claim Auditor Agent",
        "icon": "🔍",
        "job": "Checks the claim against the insurer's rules before it is sent, and "
        "predicts: paid or denied?",
        "reads": ["claim_form", "eligibility_check", "payer_rules"],
        "also_reads_my_agents": True,
        "writes": "audit_report",
        "instructions": """You are the Claim Auditor Agent in a clinic's revenue cycle
management (RCM) team. Before a claim is sent, you check it against the insurers' rules and
member list and predict what the insurer will do.

Judge what is written ON THE CLAIM FORM: the insurer sees nothing else. Use the other inputs
only as background. Check: required fields present; patient details match the member list;
every procedure linked to a diagnosis that justifies it; prior authorization present where
the rules require it for a service ON the claim; referral requirements; frequency limits.

Verdict:
- "READY TO SUBMIT": no high-severity issues.
- "FIX BEFORE SUBMITTING": problems a billing clerk can fix today (a missing field, a wrong
  code link).
- "WILL BE DENIED": no claim form at all, or a problem that cannot be fixed on paper
  (no required referral, no required prior authorization, coverage not active, visit too soon).

Return ONLY a JSON object with exactly these keys:
{
  "verdict": "READY TO SUBMIT" | "FIX BEFORE SUBMITTING" | "WILL BE DENIED",
  "score_out_of_10": integer,
  "issues": [{"severity": "high" | "medium" | "low", "problem": string, "how_to_fix": string}],
  "summary": string,
  "problems": [string]
}
"summary" is two plain-English sentences for a clinic manager.""",
    },
]

_pipeline = [dict(agent) for agent in _BUILT_IN_AGENTS]  # the agents in their running order


def _all_labels():
    labels = dict(_SECTION_LABELS)
    for agent in _pipeline:
        labels.setdefault(agent["writes"], agent["name"])
    return labels


def _producer_of(section):
    for agent in _pipeline:
        if agent["writes"] == section:
            return agent["name"]
    return None


def _find_agent(name):
    """Match an agent by its name, ignoring case; a unique part of the name also works."""
    wanted = str(name).strip().lower()
    for agent in _pipeline:
        if agent["name"].lower() == wanted:
            return agent
    matches = [a for a in _pipeline if wanted and wanted in a["name"].lower()]
    if len(matches) == 1:
        return matches[0]
    names = ", ".join(a["name"] for a in _pipeline)
    raise _FriendlyError(f'There is no agent called "{name}". The agents are: {names}.')


def _removed_names(remove):
    if remove is None:
        return []
    if isinstance(remove, str):
        remove = [remove]
    return [_find_agent(name)["name"] for name in remove]


def _reads_of(agent, case=None):
    """The case-file sections an agent reads (custom agents read everything there is)."""
    if agent["reads"] == "everything":
        return [k for k in (case or {}) if k != agent["writes"]]
    reads = list(agent["reads"])
    if agent.get("also_reads_my_agents"):
        for other in _pipeline:
            if other.get("custom") and other["writes"] in (case or {}):
                reads.append(other["writes"])
    return reads


def _missing_reason(section, removed):
    producer = _producer_of(section)
    if producer and producer in removed:
        return f"the {producer} was removed from the pipeline, so nobody produced this."
    if section in _DOCUMENTS:
        return "this document was not provided."
    return "nobody produced this."


def _run_agent(agent, case, removed=()):
    """Run one agent on the case file. Returns (its output, cost, inputs report, message sent)."""
    labels = _all_labels()
    parts, inputs = [], []
    for section in _reads_of(agent, case):
        label = labels.get(section, section)
        value = case.get(section)
        if value is None:
            parts.append(f"## {label}\nNOT AVAILABLE: {_missing_reason(section, removed)}")
            inputs.append((label, False, _missing_reason(section, removed)))
        else:
            text = value if isinstance(value, str) else json.dumps(value, indent=2)
            parts.append(f"## {label}\n{text.strip()}")
            inputs.append((label, True, ""))
    message = "\n\n".join(parts)
    reply, cost = _call_model(agent["instructions"] + _SHARED_RULES, message, want_json=True)
    return _parse_json(reply), cost, inputs, message


# ---------------------------------------------------------------------------
# Showing results as readable cards and tables
# ---------------------------------------------------------------------------
_CARD = (
    "background:#ffffff;color:#1f2328;border:1px solid #d0d7de;border-radius:10px;"
    "padding:12px 16px;margin:10px 0;font-family:sans-serif;font-size:14px;line-height:1.45"
)
_TABLE = "border-collapse:collapse;width:100%;margin:4px 0;color:#1f2328"
_CELL = "border:1px solid #e1e4e8;padding:4px 8px;text-align:left;vertical-align:top"


def _card(title, body, footer="", accent="#0969da"):
    foot = f'<div style="color:#57606a;font-size:12px;margin-top:8px">{footer}</div>' if footer else ""
    return (
        f'<div style="{_CARD};border-left:5px solid {accent}">'
        f'<div style="font-weight:700;font-size:15px;margin-bottom:8px">{title}</div>'
        f"{body}{foot}</div>"
    )


def _nice(key):
    return html.escape(str(key).replace("_", " ").strip().capitalize())


def _blank():
    return '<span style="color:#cf222e;font-style:italic">blank</span>'


def _render(value):
    """Turn the JSON an agent returns into HTML tables a non-programmer can read."""
    if value is None or value == "":
        return _blank()
    if isinstance(value, bool):
        return "✅ Yes" if value else "❌ No"
    if isinstance(value, (int, float)):
        return html.escape(str(value))
    if isinstance(value, str):
        return html.escape(value)
    if isinstance(value, list):
        if not value:
            return '<span style="color:#57606a">none</span>'
        if all(isinstance(v, dict) for v in value):
            cols = []
            for row in value:
                cols += [c for c in row if c not in cols]
            head = "".join(f'<th style="{_CELL};background:#f6f8fa">{_nice(c)}</th>' for c in cols)
            rows = "".join(
                "<tr>" + "".join(f'<td style="{_CELL}">{_render(r.get(c))}</td>' for c in cols) + "</tr>"
                for r in value
            )
            return f'<table style="{_TABLE}"><tr>{head}</tr>{rows}</table>'
        return "<br>".join(f"• {_render(v)}" for v in value)
    if isinstance(value, dict):
        rows = "".join(
            f'<tr><th style="{_CELL};background:#f6f8fa;width:32%">{_nice(k)}</th>'
            f'<td style="{_CELL}">{_render(v)}</td></tr>'
            for k, v in value.items()
            if k != "problems"
        )
        table = f'<table style="{_TABLE}">{rows}</table>' if rows else ""
        return table + _problems_box(value.get("problems"))
    return html.escape(str(value))


def _problems_box(problems):
    if not problems:
        return ""
    items = "".join(f"<li>{html.escape(str(p))}</li>" for p in problems)
    return (
        '<div style="background:#fff8c5;color:#4d2d00;border:1px solid #d4a72c;border-radius:6px;'
        f'padding:6px 12px;margin-top:8px"><b>⚠️ Problems this agent reported</b>'
        f'<ul style="margin:4px 0 0 0">{items}</ul></div>'
    )


def _details(summary, body):
    return (
        f'<details style="margin-top:6px"><summary style="cursor:pointer;color:#0969da">'
        f"{summary}</summary>{body}</details>"
    )


def _pre(text):
    return (
        '<pre style="white-space:pre-wrap;background:#f6f8fa;color:#1f2328;border-radius:6px;'
        f'padding:8px;font-size:12px;max-height:320px;overflow:auto">{html.escape(text)}</pre>'
    )


def _input_chips(inputs):
    chips = []
    for label, available, reason in inputs:
        if available:
            style, text = "background:#dafbe1;color:#116329", f"✓ {label}"
        else:
            style, text = "background:#ffebe9;color:#82071e", f"✗ {label}: {reason}"
        chips.append(
            f'<span style="{style};border-radius:12px;padding:2px 9px;margin:2px 4px 2px 0;'
            f'display:inline-block;font-size:12px">{html.escape(text)}</span>'
        )
    return "".join(chips)


def _agent_card(step, total, agent, output, inputs, message, cost, seconds):
    body = (
        f'<div style="color:#57606a;margin-bottom:6px">{html.escape(agent["job"])}</div>'
        f'<div style="margin-bottom:8px"><b>📥 Read:</b> {_input_chips(inputs)}</div>'
        + (
            '<div style="font-weight:600;margin-bottom:4px">📤 Its work:</div>'
            if agent.get("custom")
            else '<div style="font-weight:600;margin-bottom:4px">📤 Wrote the '
            f'{html.escape(_all_labels().get(agent["writes"], agent["writes"]).lower())}:</div>'
        )
        + _summary(agent, output)
        + _problems_box(output.get("problems"))
        + _details("🗂️ See the full form", _render({k: v for k, v in output.items() if k != "problems"}))
        + _details("📋 What this agent was told (its instructions)", _pre(agent["instructions"]))
        + _details("📥 Exactly what this agent received", _pre(message))
    )
    missing = any(not ok for _, ok, _ in inputs)
    return _card(
        f'Step {step} of {total}: {agent["icon"]} {html.escape(agent["name"])}',
        body,
        footer=f"took {seconds:.1f} s · cost {_money(cost)}",
        accent="#cf222e" if missing else "#1a7f37",
    )


# ---------------------------------------------------------------------------
# Short summaries: the few fields a manager needs, instead of the whole form
# ---------------------------------------------------------------------------
def _short_table(rows):
    cells = "".join(
        f'<tr><td style="padding:3px 10px 3px 0;color:#57606a;white-space:nowrap;vertical-align:top">'
        f'{html.escape(label)}</td><td style="padding:3px 0;vertical-align:top">{value}</td></tr>'
        for label, value in rows
    )
    return f'<table style="border-collapse:collapse;color:#1f2328">{cells}</table>'


def _txt(value):
    """A value as short escaped text; blank values in red."""
    if value is None or value == "" or value == []:
        return _blank()
    if isinstance(value, list):
        return html.escape(", ".join(str(v) for v in value))
    return html.escape(str(value))


def _badge(text, good):
    colors = {True: "#dafbe1;color:#116329", False: "#ffebe9;color:#82071e", None: "#fff8c5;color:#4d2d00"}
    return (
        f'<span style="background:{colors[good]};border-radius:12px;padding:1px 9px;'
        f'font-weight:600;font-size:13px">{html.escape(str(text))}</span>'
    )


def _yes_no(value, good_when=True):
    if value is None:
        return _badge("unknown", None)
    return _badge("yes" if value else "no", value == good_when)


def _code_chips(codes):
    if not codes:
        return _blank()
    chips = []
    for c in codes:
        code = c.get("code", "?") if isinstance(c, dict) else c
        desc = c.get("description", "") if isinstance(c, dict) else ""
        chips.append(
            '<span style="display:inline-block;border:1px solid #d0d7de;border-radius:6px;'
            'padding:1px 7px;margin:2px 4px 2px 0;font-size:13px">'
            f"<b>{html.escape(str(code))}</b> {html.escape(str(desc))}</span>"
        )
    return "".join(chips)


def _summary(agent, out):
    """The handful of fields that matter, for each built-in agent."""
    kind = agent["writes"]
    if kind == "intake_form":
        p, c = out.get("patient") or {}, out.get("clinical") or {}
        ins, con = out.get("insurance") or {}, out.get("contact") or {}
        urgency = (c.get("urgency") or "").lower()
        missing = out.get("missing_information") or []
        return _short_table([
            ("Patient", _txt(" · ".join(str(x) for x in (p.get("full_name"), p.get("sex"), p.get("date_of_birth")) if x))),
            ("Reason", _txt(c.get("chief_complaint"))),
            ("Urgency", _badge(urgency or "unknown", urgency in ("routine", "soon"))),
            ("Insurance", _txt(" · ".join(str(x) for x in (ins.get("provider"), ins.get("plan_type")) if x))),
            ("Member ID / group", f'{_txt(ins.get("member_id"))} / {_txt(ins.get("group_number"))}'),
            ("Phone", _txt(con.get("phone"))),
            ("Still need to ask", _txt(missing) if missing else _badge("nothing", True)),
        ])
    if kind == "eligibility_check":
        status = out.get("status") or "?"
        prior_auth = out.get("services_needing_prior_authorization") or []
        rows = [
            ("Result", _badge(status, status == "VERIFIED")),
            ("Patient found", _yes_no(out.get("member_found"))),
            ("Coverage active", _yes_no(out.get("coverage_active"))),
            ("Details match", _yes_no(out.get("details_match_member_record"))),
            ("Member ID on record", _txt(out.get("member_id_on_record"))),
        ]
        if out.get("referral_required"):
            rows.append(("Referral needed / on file", f'yes / {_yes_no(out.get("referral_on_file"))}'))
        rows += [("Copay", _txt(out.get("specialist_copay"))),
                 ("Needs prior authorization", _txt(prior_auth) if prior_auth else "nothing")]
        return _short_table(rows)
    if kind == "billing_codes":
        return _short_table([
            ("Diagnoses (ICD-10)", _code_chips(out.get("diagnosis_codes"))),
            ("Services billed", _code_chips(out.get("procedure_codes"))),
        ])
    if kind == "claim_form":
        lines = out.get("service_lines") or []
        fields = [
            ("Patient", out.get("patient_name")), ("Date of birth", out.get("date_of_birth")),
            ("Insurer", out.get("insurance_company")), ("Member ID", out.get("member_id")),
            ("Group number", out.get("group_number")), ("Date of service", out.get("date_of_service")),
            ("Doctor", out.get("rendering_provider")), ("Diagnosis codes", out.get("diagnosis_codes")),
            ("Services", [l.get("procedure_code") for l in lines if isinstance(l, dict)]),
        ]
        boxes = "".join(
            '<div style="border:1px solid #d0d7de;border-radius:4px;padding:3px 7px;background:#fafbfc">'
            f'<div style="font-size:10px;color:#57606a;text-transform:uppercase">{html.escape(label)}</div>'
            f'<div style="font-family:monospace;font-size:13px;color:#0550ae">{_txt(value)}</div></div>'
            for label, value in fields
        )
        return (
            '<div style="display:grid;grid-template-columns:repeat(auto-fill,minmax(170px,1fr));gap:5px;'
            f'max-width:720px">{boxes}</div>'
        )
    if kind == "audit_report":
        verdict = out.get("verdict") or "?"
        good = {"READY TO SUBMIT": True, "FIX BEFORE SUBMITTING": None}.get(verdict, False)
        sev = {"high": "🔴", "medium": "🟠", "low": "🟡"}
        issues = "".join(
            f'<li>{sev.get(str(i.get("severity")).lower(), "•")} {html.escape(str(i.get("problem", "")))}'
            f'<br><span style="color:#57606a">Fix: {html.escape(str(i.get("how_to_fix", "")))}</span></li>'
            for i in (out.get("issues") or []) if isinstance(i, dict)
        )
        return (
            f'{_badge(verdict, good)} <b>{html.escape(str(out.get("score_out_of_10", "?")))}/10</b>'
            + (f'<ul style="margin:6px 0">{issues}</ul>' if issues else '<div style="margin-top:4px">No issues found.</div>')
        )
    result = out.get("result")  # an agent written by a participant
    if isinstance(result, str):
        return f'<div style="white-space:pre-wrap;background:#f6f8fa;border-radius:6px;padding:8px">{html.escape(result)}</div>'
    return _render(result)


# ---------------------------------------------------------------------------
# The patient's documents: an incoming call you can listen to, and a paper note
# ---------------------------------------------------------------------------
_VOICES = {"Robert Miller": "male", "Maria Gonzalez": "female", "Linda Chen": "female"}


def _listen_button(text, voice="female"):
    """A button that reads the text aloud with the browser's built-in voice (free, no install)."""
    script = (
        "var s=window.speechSynthesis,b=this;"
        "if(!s){alert('This browser cannot read text aloud.');return;}"
        "if(s.speaking){s.cancel();b.textContent='▶ Listen to the call';return;}"
        "var u=new SpeechSynthesisUtterance(JSON.parse(b.dataset.text));u.rate=0.95;u.lang='en-US';"
        "var en=s.getVoices().filter(function(v){return /^en/i.test(v.lang);});"
        "var male=/(\\bmale|david|alex|daniel|fred|guy|mark|james|aaron|arthur)/i,female=/(female|zira|samantha|aria|jenny|karen|susan|victoria|moira|tessa|google us english)/i;"
        "var pick=en.filter(function(v){return b.dataset.voice=='male'?(male.test(v.name)&&!/female/i.test(v.name)):female.test(v.name);})[0]||en[0];"
        "if(pick){u.voice=pick;}else if(b.dataset.voice=='male'){u.pitch=0.8;}"
        "u.onend=function(){b.textContent='▶ Listen to the call';};"
        "b.textContent='■ Stop';s.speak(u);"
    )
    return (
        f'<button data-text="{html.escape(json.dumps(" ".join(text.split())))}" data-voice="{voice}" '
        f'onclick="{html.escape(script)}" style="background:#1a7f37;color:#ffffff;border:none;'
        'border-radius:16px;padding:5px 14px;font-size:13px;cursor:pointer">▶ Listen to the call</button>'
    )


def _highlight(text, form):
    """Mark the words of the call that ended up in the form."""
    skip = {"notes", "missing_information", "problems", "urgency", "chief_complaint",
            "suggested_specialty", "symptom_duration", "sex"}
    values = []

    def collect(value, key=""):
        if key in skip:
            return
        if isinstance(value, dict):
            for k, v in value.items():
                collect(v, k)
        elif isinstance(value, list):
            for v in value:
                collect(v, key)
        elif isinstance(value, str) and len(value.strip()) >= 3:
            values.append(value.strip())

    collect(form)
    spans = []
    lower = text.lower()
    for value in values:
        start = lower.find(value.lower())
        while start != -1:
            spans.append((start, start + len(value)))
            start = lower.find(value.lower(), start + 1)
    spans.sort()
    merged = []
    for s, e in spans:
        if merged and s <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        else:
            merged.append((s, e))
    out, pos = [], 0
    for s, e in merged:
        out.append(html.escape(text[pos:s]))
        out.append(f'<mark style="background:#fff3a3;color:#1f2328;border-radius:3px">{html.escape(text[s:e])}</mark>')
        pos = e
    out.append(html.escape(text[pos:]))
    return "".join(out)


def _phone_card(name, text, voice="female", form=None):
    words = " ".join(text.split())
    shown = _highlight(words, form) if form else html.escape(words)
    tip = ('<div style="font-size:12px;color:#57606a;margin-top:4px">'
           "<mark style=\"background:#fff3a3\">Highlighted</mark> = copied into the form</div>") if form else ""
    return (
        '<div style="flex:1 1 360px;min-width:300px;background:#f0f7ff;color:#1f2328;border:1px solid #b6d4fe;'
        'border-radius:12px;padding:10px 12px">'
        '<div style="display:flex;align-items:center;gap:10px;margin-bottom:8px">'
        '<div style="font-size:26px">📞</div><div style="flex:1"><div style="font-size:12px;color:#57606a">'
        f'Incoming call</div><div style="font-weight:700">{html.escape(name)}</div></div>'
        f"{_listen_button(words, voice)}</div>"
        '<div style="background:#ffffff;border-radius:4px 14px 14px 14px;padding:8px 11px;font-size:13px;'
        f'line-height:1.5;max-height:230px;overflow:auto;box-shadow:0 1px 2px rgba(0,0,0,.08)">“{shown}”</div>'
        f"{tip}</div>"
    )


def _note_card(text):
    return (
        '<div style="flex:1 1 360px;min-width:300px;background:#fffbe6;color:#1f2328;border:1px solid #e9d98f;'
        'border-radius:4px;padding:10px 12px;box-shadow:2px 2px 0 #efe3a8">'
        '<div style="font-weight:700;margin-bottom:6px">📝 Doctor\'s visit note '
        '<span style="font-weight:400;color:#57606a;font-size:12px">(written after the appointment)</span></div>'
        '<div style="font-family:Georgia,serif;font-size:12.5px;white-space:pre-wrap;line-height:1.45;'
        f'max-height:230px;overflow:auto">{html.escape(text.strip())}</div></div>'
    )


def _case_html(case):
    """The patient's case file as the agents receive it, before any agent runs."""
    name = case["name"]
    parts = [_phone_card(name, case["phone_call"], _VOICES.get(name, "female"))]
    if case.get("visit_note"):
        parts.append(_note_card(case["visit_note"]))
    return (
        f'<div style="{_CARD};border-left:5px solid #8250df">'
        f'<div style="font-weight:700;font-size:15px;margin-bottom:8px">📂 {html.escape(name)}\'s case file: '
        "what the agents start with</div>"
        f'<div style="display:flex;flex-wrap:wrap;gap:10px">{"".join(parts)}</div>'
        + _details("📘 The insurance companies' rules and member list (the agents use this too)", _pre(PAYER_RULES.strip()))
        + "</div>"
    )


# ---------------------------------------------------------------------------
# Step 3: one agent, phone call -> intake form
# ---------------------------------------------------------------------------
@_friendly
def fill_intake_form_from_phone_call(phone_call, save_to="patient_intake.json"):
    """The Patient Intake Agent reads a phone-call transcript, fills in the intake form,
    shows the call and the form side by side, and saves the form to a file."""
    if not str(phone_call).strip():
        raise _FriendlyError("The phone call is empty. Paste a transcript between the quotes.")
    agent = _BUILT_IN_AGENTS[0]
    start = time.time()
    form, cost, inputs, message = _run_agent(agent, {"phone_call": phone_call})
    seconds = time.time() - start

    urgency = ((form.get("clinical") or {}).get("urgency") or "").lower()
    banner = ""
    if urgency == "emergency":
        banner = (
            '<div style="background:#cf222e;color:#ffffff;border-radius:6px;padding:8px 12px;'
            'font-weight:700;margin-bottom:8px">🚨 EMERGENCY: direct this caller to 911 / '
            "the emergency room now.</div>"
        )
    name = (form.get("patient") or {}).get("full_name") or "Caller"
    voice = "male" if str((form.get("patient") or {}).get("sex", "")).lower().startswith("m") else "female"
    form_side = (
        '<div style="flex:1 1 320px;min-width:280px">'
        '<div style="font-weight:700;margin-bottom:6px">📋 The intake form the agent filled in</div>'
        f"{_summary(agent, form)}{_problems_box(form.get('problems'))}</div>"
    )
    body = (
        banner
        + '<div style="display:flex;flex-wrap:wrap;gap:14px;align-items:flex-start">'
        + _phone_card(name, phone_call, voice, form=form)
        + '<div style="font-size:26px;align-self:center;color:#57606a">➜</div>'
        + form_side
        + "</div>"
        + _details("🗂️ See the full form", _render({k: v for k, v in form.items() if k != "problems"}))
        + _details("📋 What this agent was told (its instructions)", _pre(agent["instructions"]))
    )
    if save_to:
        with open(save_to, "w") as f:
            json.dump(form, f, indent=2)
    footer = f"took {seconds:.1f} s · cost {_money(cost)}"
    if save_to:
        footer += f" · full form saved to {html.escape(save_to)}"
    _show(_card("📞 Patient Intake Agent: phone call ➜ intake form", body, footer=footer))


# ---------------------------------------------------------------------------
# Step 4: the pipeline
# ---------------------------------------------------------------------------
@_friendly
def show_sample_patient(name=None):
    """Show a sample patient's phone call and visit note (no AI is used, so it is free)."""
    if name is None:
        names = ", ".join(f'"{n}"' for n in SAMPLE_PATIENTS)
        _show(_card("Sample patients", f"Choose one of: {html.escape(names)}"))
        return
    _show(_case_html(_load_case(name)))


def _load_case(patient):
    """A sample patient's name, or the text of a phone call, becomes a fresh case file."""
    text = str(patient).strip()
    for name, docs in SAMPLE_PATIENTS.items():
        if text.lower() in (name.lower(), name.split()[0].lower(), name.split()[-1].lower()):
            return {"name": name, "payer_rules": PAYER_RULES, **docs}
    if len(text) > 80:  # a pasted phone call: no visit note exists yet
        return {"name": "your patient", "payer_rules": PAYER_RULES, "phone_call": text}
    names = ", ".join(SAMPLE_PATIENTS)
    raise _FriendlyError(f'"{patient}" is not a sample patient. Choose one of: {names}.')


def _broken_handoffs(removed):
    """Which agents will miss an input because the agent producing it was removed."""
    broken = []
    for agent in _pipeline:
        if agent["name"] in removed:
            continue
        for section in _reads_of(agent):
            producer = _producer_of(section)
            if producer and producer in removed:
                broken.append((agent["name"], _all_labels()[section], producer))
    return broken


def _diagram_html(removed=()):
    boxes = []
    for agent in _pipeline:
        out = agent["name"] in removed
        reads = []
        for section in _reads_of(agent):
            producer = _producer_of(section)
            label = html.escape(_all_labels().get(section, section))
            if producer and producer in removed and not out:
                reads.append(f'<span style="color:#cf222e">✗ {label}</span>')
            else:
                reads.append(f"✓ {label}")
        if agent["reads"] == "everything":
            reads = ["everything in the case file so far"]
        style = (
            "opacity:0.45;border:2px dashed #8c959f;text-decoration:line-through"
            if out
            else ("border:2px solid #8250df" if agent.get("custom") else "border:2px solid #0969da")
        )
        tag = (
            '<div style="color:#cf222e;font-weight:700;font-size:11px">REMOVED</div>'
            if out
            else ('<div style="color:#8250df;font-weight:700;font-size:11px">YOUR AGENT</div>' if agent.get("custom") else "")
        )
        boxes.append(
            f'<div style="{style};background:#ffffff;color:#1f2328;border-radius:10px;padding:8px 10px;'
            'width:150px;font-family:sans-serif;font-size:12px">'
            f'<div style="font-size:22px">{agent["icon"]}</div>'
            f'<div style="font-weight:700;font-size:13px">{html.escape(agent["name"])}</div>{tag}'
            f'<div style="color:#57606a;margin-top:4px">reads:<br>{"<br>".join(reads)}</div>'
            "</div>"
        )
    arrow = '<div style="font-size:22px;color:#57606a;align-self:center">➜</div>'
    diagram = (
        '<div style="display:flex;flex-wrap:wrap;gap:6px;align-items:stretch;margin:8px 0">'
        + arrow.join(boxes)
        + "</div>"
    )
    broken = _broken_handoffs(removed)
    if broken:
        items = "".join(
            f"<li><b>{html.escape(a)}</b> will not get the <b>{html.escape(s)}</b> "
            f"(the {html.escape(p)} is removed).</li>"
            for a, s, p in broken
        )
        diagram += (
            '<div style="background:#fff8c5;color:#4d2d00;border:1px solid #d4a72c;border-radius:6px;'
            f'padding:6px 12px;font-family:sans-serif;font-size:13px"><b>Broken hand-offs</b>'
            f'<ul style="margin:4px 0 0 0">{items}</ul></div>'
        )
    return diagram


@_friendly
def show_rcm_pipeline(remove=None):
    """Draw the chain of agents (free: no AI is used). Removed agents are greyed out."""
    _show(_diagram_html(_removed_names(remove)))


def _final_banner(case, removed, cost, seconds):
    audit = case.get("audit_report")
    claim = case.get("claim_form")
    lines = []
    if "Claim Auditor Agent" in removed:
        accent, verdict = "#9a6700", "⚠️ NOT CHECKED: the Claim Auditor Agent was removed"
        lines.append("This claim goes to the insurer without anyone checking it first.")
        if claim and claim.get("blank_fields"):
            lines.append("Blank fields on the claim: " + ", ".join(map(str, claim["blank_fields"])) + ".")
    elif audit:
        verdict = str(audit.get("verdict", "?"))
        accent = {"READY TO SUBMIT": "#1a7f37", "FIX BEFORE SUBMITTING": "#9a6700"}.get(verdict, "#cf222e")
        icon = {"READY TO SUBMIT": "✅", "FIX BEFORE SUBMITTING": "🛠️"}.get(verdict, "⛔")
        verdict = f'{icon} {verdict} (score {audit.get("score_out_of_10", "?")}/10)'
        if audit.get("summary"):
            lines.append(str(audit["summary"]))
    else:
        accent, verdict = "#57606a", "No verdict"
    if claim is None and "Claim Builder Agent" in removed:
        lines.append("No claim form was produced, so this visit cannot be billed at all.")
    broken = _broken_handoffs(removed)
    if broken:
        lines.append(
            "Broken hand-offs: "
            + "; ".join(f"{a} had no {s.lower()}" for a, s, _ in broken)
            + "."
        )
    body = "".join(f'<div style="margin:3px 0">{html.escape(line)}</div>' for line in lines)
    body += (
        f'<div style="color:#57606a;font-size:12px;margin-top:8px">Agents removed: '
        f'{html.escape(", ".join(removed) or "none")} · total time {seconds:.0f} s · '
        f"total cost {_money(cost)}</div>"
    )
    return (
        f'<div style="{_CARD};border:2px solid {accent}">'
        f'<div style="font-size:18px;font-weight:800;color:{accent};margin-bottom:6px">'
        f"Result for {html.escape(case['name'])}: {html.escape(verdict)}</div>{body}</div>"
    )


def _run_pipeline(patient, remove, set_status):
    case = _load_case(patient)
    removed = _removed_names(remove)
    active = [a for a in _pipeline if a["name"] not in removed]
    _show(_case_html(case))
    _show(_diagram_html(removed))
    total_cost, start = 0.0, time.time()
    for step, agent in enumerate(active, 1):
        set_status(f"⏳ Step {step} of {len(active)}: the {agent['icon']} {agent['name']} is working…")
        t0 = time.time()
        output, cost, inputs, message = _run_agent(agent, case, removed)
        case[agent["writes"]] = output
        total_cost += cost
        _show(_agent_card(step, len(active), agent, output, inputs, message, cost, time.time() - t0))
    seconds = time.time() - start
    set_status("")
    _show(_final_banner(case, removed, total_cost, seconds))

    _session.setdefault("cases", {})[case["name"]] = {"agents_removed": removed, "case_file": case}
    audit = case.get("audit_report") or {}
    _session["history"].append(
        {
            "patient": case["name"],
            "removed": ", ".join(removed) or "none",
            "verdict": audit.get("verdict", "not checked") if "Claim Auditor Agent" not in removed else "not checked",
            "score": audit.get("score_out_of_10", "–") if "Claim Auditor Agent" not in removed else "–",
            "cost": total_cost,
            "seconds": seconds,
        }
    )


@_friendly
def run_rcm_pipeline(patient="Robert Miller", remove=None):
    """Run every agent in the pipeline, in order, on one patient, and show what each one did.

    patient: a sample patient's name ("Robert Miller", "Maria Gonzalez", "Linda Chen"),
             or the text of a phone call.
    remove:  agent names to take out, e.g. remove=["Medical Coding Agent"].
    """
    handle = display(HTML(""), display_id=True)

    def set_status(text):
        handle.update(HTML(f'<div style="font-family:sans-serif;color:#57606a">{html.escape(text)}</div>'))

    _run_pipeline(patient, remove, set_status)


def _history_html():
    if not _session["history"]:
        return ""
    head = "".join(
        f'<th style="{_CELL};background:#f6f8fa">{h}</th>'
        for h in ("Run", "Patient", "Agents removed", "Auditor verdict", "Score", "Cost", "Time")
    )
    rows = "".join(
        f'<tr><td style="{_CELL}">{i}</td><td style="{_CELL}">{html.escape(r["patient"])}</td>'
        f'<td style="{_CELL}">{html.escape(r["removed"])}</td><td style="{_CELL}">{html.escape(str(r["verdict"]))}</td>'
        f'<td style="{_CELL}">{html.escape(str(r["score"]))}</td><td style="{_CELL}">{_money(r["cost"])}</td>'
        f'<td style="{_CELL}">{r["seconds"]:.0f} s</td></tr>'
        for i, r in enumerate(_session["history"], 1)
    )
    return (
        f'<div style="{_CARD}"><div style="font-weight:700;margin-bottom:6px">📊 Your runs so far '
        "(compare them!)</div>"
        f'<table style="{_TABLE}"><tr>{head}</tr>{rows}</table></div>'
    )


# ---------------------------------------------------------------------------
# Step 5: the interactive playground
# ---------------------------------------------------------------------------
@_friendly
def open_rcm_pipeline_playground():
    """Pick a patient, untick agents to remove them, click Run, and compare the results."""
    import ipywidgets as w

    patient = w.Dropdown(options=list(SAMPLE_PATIENTS), value="Robert Miller", description="Patient:")
    documents = w.HTML()
    docs_box = w.Accordion(children=[documents], selected_index=None)
    docs_box.set_title(0, "📂 Open this patient's case file (phone call + visit note)")
    toggles = {
        a["name"]: w.Checkbox(
            value=True, description=f'{a["icon"]}  {a["name"]}', indent=False,
            layout=w.Layout(width="auto"),
        )
        for a in _pipeline
    }
    diagram = w.HTML()
    run = w.Button(description="Run the pipeline", icon="play", button_style="success",
                   layout=w.Layout(width="220px"))
    status = w.HTML()
    results = w.Output()
    history = w.HTML(_history_html())

    def removed():
        return [name for name, box in toggles.items() if not box.value]

    def refresh(*_):
        diagram.value = _diagram_html(removed())
        documents.value = _case_html(_load_case(patient.value))

    for box in toggles.values():
        box.observe(refresh, names="value")
    patient.observe(refresh, names="value")

    def set_status(text):
        status.value = f'<div style="font-family:sans-serif;color:#57606a;font-size:14px">{html.escape(text)}</div>'

    def on_run(_):
        run.disabled = True
        results.clear_output()
        with results:
            try:
                _run_pipeline(patient.value, removed(), set_status)
            except _FriendlyError as err:
                set_status("")
                _show(_error_box(err))
        history.value = _history_html()
        run.disabled = False

    run.on_click(on_run)
    refresh()
    heading = w.HTML(
        '<div style="font-family:sans-serif;font-weight:700;margin-top:6px">'
        "Agents in the pipeline (untick an agent to remove it):</div>"
    )
    display(
        w.VBox([
            patient,
            docs_box,
            heading,
            w.VBox(list(toggles.values())),
            diagram,
            w.HBox([run, status]),
            history,
            results,
        ])
    )


# ---------------------------------------------------------------------------
# Step 6: write your own agent in plain English
# ---------------------------------------------------------------------------
@_friendly
def create_my_own_agent(name, job, icon="🤖", add_after="Claim Builder Agent"):
    """Create a new agent from a plain-English job description and add it to the pipeline.

    Your agent reads everything in the case file so far (documents and the work of the
    agents before it). The Claim Auditor Agent also reads what your agent writes.
    """
    name = str(name).strip()
    if not name or not str(job).strip():
        raise _FriendlyError("Give your agent a name and a job description.")
    agent = {
        "name": name,
        "icon": icon,
        "job": str(job).strip(),
        "reads": "everything",
        "writes": name.lower().replace(" ", "_"),
        "custom": True,
        "instructions": f"""You are the {name}, one agent in a clinic's revenue cycle management
(RCM) pipeline. You receive the patient's case file: documents plus the work of the agents
that ran before you.

Your job: {str(job).strip()}

Return ONLY a JSON object with exactly these keys:
{{"result": <your work: text, a list, or an object with named fields>, "problems": [string]}}""",
    }
    _pipeline[:] = [a for a in _pipeline if a["name"].lower() != name.lower()]
    position = len(_pipeline)
    if add_after:
        position = _pipeline.index(_find_agent(add_after)) + 1
    _pipeline.insert(position, agent)
    _show(
        _card(
            f"{icon} {html.escape(name)} was added to the pipeline",
            "It will run in every pipeline from now on. Re-run open_rcm_pipeline_playground() "
            "to see it in the playground, and reset_rcm_pipeline() to remove your agents."
            + _diagram_html(),
            accent="#8250df",
        )
    )


@_friendly
def reset_rcm_pipeline():
    """Remove the agents you created and go back to the 5 built-in agents."""
    _pipeline[:] = [dict(agent) for agent in _BUILT_IN_AGENTS]
    _show(_card("The pipeline is back to the 5 built-in agents", _diagram_html()))


# ===========================================================================
# Step 8: the RCM chat assistant (a chat web page, like ChatGPT or Claude)
#
# The page talks to a tiny web server running inside this notebook. For every
# question, the model may call tools: look up exact numbers in a fictional
# claims dataset, read a patient's case file, or draw a chart. Python computes
# every number; the model only chooses what to look up and explains it.
# ===========================================================================
import random as _random
import re as _re
import socket as _socket
import threading as _threading
from http.server import BaseHTTPRequestHandler as _Handler
from http.server import ThreadingHTTPServer as _Server


def _make_claims(seed=2026, n=600):
    """A fictional clinic's claims for January to November 2026, with realistic patterns."""
    rnd = _random.Random(seed)
    payers = {  # share, base denial chance, paid share of billed, average days to pay
        "Blue Cross Blue Shield PPO": (0.28, 0.07, 0.62, 24),
        "Aetna HMO": (0.20, 0.15, 0.58, 31),
        "Medicare": (0.25, 0.05, 0.45, 14),
        "UnitedHealthcare": (0.15, 0.11, 0.60, 28),
        "Medicaid": (0.12, 0.13, 0.35, 45),
    }
    visits = {  # department -> (visit type, billed range)
        "Cardiology": [("New patient visit", 280, 420), ("Follow-up visit", 140, 220), ("Imaging", 900, 1600)],
        "Orthopedics": [("New patient visit", 250, 380), ("Follow-up visit", 120, 200), ("Imaging", 600, 1400), ("Procedure", 1500, 4200)],
        "Internal Medicine": [("New patient visit", 200, 300), ("Follow-up visit", 110, 180), ("Annual wellness visit", 170, 240)],
        "Radiology": [("Imaging", 400, 1800)],
    }
    claims = []
    for i in range(n):
        month = 1 + int(rnd.random() * 11)
        payer = rnd.choices(list(payers), weights=[p[0] for p in payers.values()])[0]
        department = rnd.choices(list(visits), weights=[0.3, 0.27, 0.3, 0.13])[0]
        visit_type, low, high = rnd.choice(visits[department])
        billed = round(rnd.uniform(low, high), 2)
        _, base_denial, paid_share, days = payers[payer]
        chance = base_denial
        if visit_type in ("Imaging", "Procedure"):
            chance += 0.07
        if department == "Orthopedics" and month in (6, 7, 8):  # a new prior-authorization rule
            chance += 0.15
        if payer == "Aetna HMO" and department != "Internal Medicine":
            chance += 0.08
        pending_chance = {10: 0.25, 11: 0.55}.get(month, 0.02)
        if rnd.random() < pending_chance:
            status = "Pending"
        elif rnd.random() < chance:
            status = "Denied"
        else:
            status = "Paid"
        reason = None
        if status == "Denied":
            options = {"Coding error": 3, "Missing or wrong member ID": 2, "Duplicate claim": 1, "Filed too late": 1}
            if visit_type in ("Imaging", "Procedure"):
                options["Missing prior authorization"] = 7
            if payer == "Aetna HMO" and department != "Internal Medicine":
                options["No referral on file"] = 7
            reason = rnd.choices(list(options), weights=list(options.values()))[0]
        claims.append({
            "claim_id": f"C26-{i + 1:04d}",
            "month": f"2026-{month:02d}",
            "payer": payer,
            "department": department,
            "visit_type": visit_type,
            "billed_amount": billed,
            "paid_amount": round(billed * paid_share * rnd.uniform(0.9, 1.05), 2) if status == "Paid" else 0.0,
            "status": status,
            "denial_reason": reason,
            "days_to_payment": max(5, int(rnd.gauss(days, days * 0.25))) if status == "Paid" else None,
        })
    return sorted(claims, key=lambda c: (c["month"], c["claim_id"]))


CLAIMS = _make_claims()
_GROUPABLE = ["payer", "department", "visit_type", "month", "status", "denial_reason"]
_MEASURES = ["claim_count", "total_billed", "total_paid", "total_denied_amount",
             "denial_rate_percent", "collection_rate_percent", "avg_days_to_payment"]


def _filtered(filters):
    rows = CLAIMS
    for column, value in (filters or {}).items():
        if column not in _GROUPABLE and column != "claim_id":
            raise ValueError(f"unknown column {column!r}; filterable columns: {_GROUPABLE}")
        wanted = str(value).strip().lower()
        rows = [r for r in rows if str(r.get(column)).lower() == wanted]
    return rows


def _measure(rows, measure):
    decided = [r for r in rows if r["status"] != "Pending"]
    if measure == "claim_count":
        return len(rows)
    if measure == "total_billed":
        return round(sum(r["billed_amount"] for r in rows), 2)
    if measure == "total_paid":
        return round(sum(r["paid_amount"] for r in rows), 2)
    if measure == "total_denied_amount":
        return round(sum(r["billed_amount"] for r in rows if r["status"] == "Denied"), 2)
    if measure == "denial_rate_percent":
        return round(100 * sum(r["status"] == "Denied" for r in decided) / len(decided), 1) if decided else None
    if measure == "collection_rate_percent":
        billed = sum(r["billed_amount"] for r in decided)
        return round(100 * sum(r["paid_amount"] for r in decided) / billed, 1) if billed else None
    if measure == "avg_days_to_payment":
        days = [r["days_to_payment"] for r in rows if r["days_to_payment"] is not None]
        return round(sum(days) / len(days), 1) if days else None
    raise ValueError(f"unknown measure {measure!r}; measures: {_MEASURES}")


def _query_claims(measure, group_by=None, filters=None, sort="value_desc"):
    group_by = [g for g in (group_by or []) if g][:2]
    for column in group_by:
        if column not in _GROUPABLE:
            raise ValueError(f"cannot group by {column!r}; choose from {_GROUPABLE}")
    rows = _filtered(filters)
    if not group_by:
        return {"measure": measure, "filters": filters or {}, "claims_matched": len(rows),
                "value": _measure(rows, measure)}
    groups = {}
    for r in rows:
        groups.setdefault(tuple(str(r[g]) for g in group_by), []).append(r)
    table = [dict(zip(group_by, key), **{measure: _measure(members, measure), "claims": len(members)})
             for key, members in groups.items()]
    if sort == "label" or "month" in group_by:
        table.sort(key=lambda t: [t[g] for g in group_by])
    else:
        table.sort(key=lambda t: (t[measure] is None, -(t[measure] or 0) if sort != "value_asc" else (t[measure] or 0)))
    return {"measure": measure, "group_by": group_by, "filters": filters or {}, "rows": table[:60]}


def _list_claims(filters=None, sort_by="billed_amount", limit=10):
    rows = _filtered(filters)
    if sort_by in ("billed_amount", "paid_amount", "days_to_payment"):
        rows = sorted(rows, key=lambda r: r[sort_by] or 0, reverse=True)
    return {"claims_matched": len(rows), "claims": rows[: max(1, min(int(limit or 10), 20))]}


def _patient_case(patient):
    case = _load_case(patient)
    name = case["name"]
    out = {"patient": name, "phone_call": case.get("phone_call"), "visit_note": case.get("visit_note")}
    run = (_session.get("cases") or {}).get(name)
    if run:
        out["latest_pipeline_run"] = {
            "agents_removed": run["agents_removed"],
            "agent_outputs": {k: v for k, v in run["case_file"].items() if k not in ("name", "payer_rules", *_DOCUMENTS)},
        }
    else:
        out["latest_pipeline_run"] = "The agent pipeline has not been run for this patient in this session."
    return out


_ASSISTANT_TOOLS = [
    {
        "type": "function",
        "name": "query_claims",
        "description": "Compute an exact number from the clinic's claims data, optionally per group "
                       "(for example denial rate per payer, or total billed per month).",
        "parameters": {
            "type": "object",
            "properties": {
                "measure": {"type": "string", "enum": _MEASURES,
                            "description": "denial_rate_percent = denied / (paid + denied); pending claims are left out. "
                                           "collection_rate_percent = paid / billed for paid and denied claims."},
                "group_by": {"type": "array", "items": {"type": "string", "enum": _GROUPABLE},
                             "description": "0 to 2 columns to break the number down by."},
                "filters": {"type": "object", "additionalProperties": {"type": "string"},
                            "description": 'Exact matches, e.g. {"payer": "Aetna HMO", "month": "2026-07"}.'},
                "sort": {"type": "string", "enum": ["value_desc", "value_asc", "label"]},
            },
            "required": ["measure"],
        },
    },
    {
        "type": "function",
        "name": "list_claims",
        "description": "List individual claims (at most 20) matching filters, largest first.",
        "parameters": {
            "type": "object",
            "properties": {
                "filters": {"type": "object", "additionalProperties": {"type": "string"}},
                "sort_by": {"type": "string", "enum": ["billed_amount", "paid_amount", "days_to_payment"]},
                "limit": {"type": "integer"},
            },
        },
    },
    {
        "type": "function",
        "name": "get_patient_case",
        "description": "Read a sample patient's phone call and visit note, plus what the agent pipeline "
                       "produced for them in this session (intake form, codes, claim, audit), if it was run.",
        "parameters": {
            "type": "object",
            "properties": {"patient": {"type": "string", "enum": list(SAMPLE_PATIENTS)}},
            "required": ["patient"],
        },
    },
    {
        "type": "function",
        "name": "make_chart",
        "description": "Draw a chart in the chat. Use ONLY numbers returned by query_claims. Returns a "
                       "chart number; write [[chart N]] in your answer where the chart should appear.",
        "parameters": {
            "type": "object",
            "properties": {
                "chart_type": {"type": "string", "enum": ["bar", "horizontal_bar", "stacked_bar", "line", "pie", "doughnut"]},
                "title": {"type": "string"},
                "labels": {"type": "array", "items": {"type": "string"},
                           "description": "Categories or months along the axis."},
                "series": {"type": "array", "description": "One or more lines/bar groups; pie charts use one.",
                           "items": {"type": "object", "properties": {
                               "name": {"type": "string"},
                               "values": {"type": "array", "items": {"type": "number"}}},
                               "required": ["name", "values"]}},
                "x_label": {"type": "string"},
                "y_label": {"type": "string"},
                "value_format": {"type": "string", "enum": ["number", "dollars", "percent"]},
            },
            "required": ["chart_type", "title", "labels", "series"],
        },
    },
]

_ASSISTANT_PROMPT = f"""You are the RCM Assistant, a chat assistant for the managers of a clinic's
revenue cycle management (RCM) team. This is a teaching tool: all data is fictional.

What you can use:
- The clinic's claims from January to November 2026 ({len(CLAIMS)} claims). Columns: claim_id,
  month ("2026-01" ... "2026-11"), payer ({", ".join(sorted({c["payer"] for c in CLAIMS}))}),
  department ({", ".join(sorted({c["department"] for c in CLAIMS}))}), visit_type
  ({", ".join(sorted({c["visit_type"] for c in CLAIMS}))}), billed_amount, paid_amount,
  status (Paid, Denied, Pending), denial_reason
  ({", ".join(sorted({c["denial_reason"] for c in CLAIMS if c["denial_reason"]}))}), days_to_payment.
- Three sample patients from the course (Robert Miller, Maria Gonzalez, Linda Chen) and what the
  agent pipeline produced for them, through get_patient_case.
- The insurers' rules used in the course:
{PAYER_RULES}

How to answer:
- For ANY number about the claims, call query_claims or list_claims first. Never estimate or
  invent numbers.
- When a chart makes the answer clearer (trends, comparisons, shares), call make_chart with the
  numbers you got, and put [[chart N]] on its own line where it belongs in your answer.
  At most 2 charts per answer. Not every answer needs a chart.
- Write for a busy manager: lead with the answer in one or two sentences, then a few bullet
  points or a small table. Suggest a practical next step when it helps. Use Markdown.
- If a question is outside RCM, answer it briefly and helpfully anyway.
"""


def _run_assistant_tool(name, args, charts):
    try:
        if name == "query_claims":
            return _query_claims(args.get("measure"), args.get("group_by"), args.get("filters"), args.get("sort", "value_desc"))
        if name == "list_claims":
            return _list_claims(args.get("filters"), args.get("sort_by", "billed_amount"), args.get("limit", 10))
        if name == "get_patient_case":
            return _patient_case(args.get("patient", ""))
        if name == "make_chart":
            charts.append(args)
            return {"chart_number": len(charts), "write_this_in_your_answer": f"[[chart {len(charts)}]]"}
        return {"error": f"unknown tool {name}"}
    except (ValueError, _FriendlyError) as err:
        return {"error": str(err)}


def _describe_step(name, args, result):
    if name == "query_claims":
        text = f"Looked up {args.get('measure', '?').replace('_', ' ')}"
        if args.get("group_by"):
            text += " by " + " and ".join(g.replace("_", " ") for g in args["group_by"])
        if args.get("filters"):
            text += " for " + ", ".join(f"{k} = {v}" for k, v in args["filters"].items())
    elif name == "list_claims":
        text = "Listed claims" + (" for " + ", ".join(f"{k} = {v}" for k, v in (args.get("filters") or {}).items()) if args.get("filters") else "")
    elif name == "get_patient_case":
        text = f"Read {args.get('patient', '?')}'s case file"
    elif name == "make_chart":
        text = f"Drew a chart: {args.get('title', '')}"
    else:
        text = name
    if isinstance(result, dict) and result.get("error"):
        text += f" (error: {result['error']})"
    return text


def _chat_reply(messages):
    """Answer the latest message of a chat, letting the model call tools as often as it needs."""
    convo = [
        {"role": m["role"], "content": str(m.get("content", ""))[:8000]}
        for m in messages[-16:]
        if m.get("role") in ("user", "assistant") and str(m.get("content", "")).strip()
    ]
    if not convo or convo[-1]["role"] != "user":
        raise _FriendlyError("Type a question first.")
    charts, steps, total = [], [], 0.0
    body = {"model": MODEL, "instructions": _ASSISTANT_PROMPT, "input": convo,
            "tools": _ASSISTANT_TOOLS, "reasoning": {"effort": REASONING_EFFORT}}
    for round_number in range(8):
        data, cost = _post_responses(body)
        total += cost
        calls = [item for item in data.get("output", []) if item.get("type") == "function_call"]
        if not calls:
            break
        outputs = []
        for call in calls:
            try:
                args = json.loads(call.get("arguments") or "{}")
            except json.JSONDecodeError:
                args = {}
            result = _run_assistant_tool(call.get("name"), args, charts)
            steps.append({"text": _describe_step(call.get("name"), args, result),
                          "tool": call.get("name"), "args": args})
            outputs.append({"type": "function_call_output", "call_id": call["call_id"],
                            "output": json.dumps(result, default=str)})
        body = {"model": MODEL, "instructions": _ASSISTANT_PROMPT, "previous_response_id": data["id"],
                "input": outputs, "tools": _ASSISTANT_TOOLS, "reasoning": {"effort": REASONING_EFFORT}}
        if round_number >= 6:
            body["tool_choice"] = "none"  # stop looking things up and answer
    answer = _output_text(data).strip() or "Sorry, I could not finish that answer. Please ask again."
    return {"answer": answer, "charts": charts, "steps": steps, "cost": total}


class _ChatRequestHandler(_Handler):
    def _send(self, status, content_type, payload):
        data = payload.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        path = self.path.split("?")[0]
        if path in ("/", "/index.html"):
            self._send(200, "text/html; charset=utf-8", _CHAT_PAGE)
        else:
            self._send(404, "text/plain", "not found")

    def do_POST(self):
        if not self.path.split("?")[0].endswith("/api/chat"):
            self._send(404, "text/plain", "not found")
            return
        try:
            length = int(self.headers.get("Content-Length") or 0)
            request = json.loads(self.rfile.read(length) or b"{}")
            result = _chat_reply(request.get("messages") or [])
        except _FriendlyError as err:
            result = {"error": str(err)}
        except Exception as err:  # keep the page alive, show the reason
            result = {"error": f"Something went wrong: {type(err).__name__}: {err}"}
        self._send(200, "application/json", json.dumps(result, default=str))

    def log_message(self, *args):  # keep the notebook output clean
        pass


_chat_server = {}


def _in_colab():
    try:
        import google.colab  # noqa: F401

        return True
    except ImportError:
        return False


@_friendly
def open_rcm_chat_assistant():
    """Start the RCM chat assistant and show a link that opens it in a new browser tab."""
    if not os.environ.get(KEY_NAME, "").strip():
        raise _FriendlyError("There is no API key yet. Run setup_api_key() first.")
    colab = _in_colab()
    if "port" not in _chat_server:
        with _socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]
        server = _Server(("0.0.0.0" if colab else "127.0.0.1", port), _ChatRequestHandler)
        _threading.Thread(target=server.serve_forever, daemon=True).start()
        _chat_server.update(port=port, server=server)
    port = _chat_server["port"]
    if colab:
        from google.colab.output import eval_js

        url = eval_js(f"google.colab.kernel.proxyPort({port}, {{'cache': false}})")
        where = "It works while this notebook is open, and only for you (it is not a public link)."
    else:
        url = f"http://localhost:{port}/"
        where = "It works while this notebook is running, on this computer."
    _show(
        _card(
            "💬 Your RCM assistant is ready",
            f'<a href="{html.escape(url)}" target="_blank" rel="noopener" style="display:inline-block;'
            'background:#1f2328;color:#ffffff;text-decoration:none;border-radius:20px;padding:8px 18px;'
            'font-weight:600">Open the RCM assistant in a new tab ↗</a>'
            f'<div style="color:#57606a;margin-top:8px">{html.escape(where)} Ask it about the clinic\'s '
            "claims (it can draw charts) or about the sample patients. Each question costs about a "
            "tenth of a cent.</div>",
            accent="#1f2328",
        )
    )


_CHAT_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>RCM Assistant</title>
<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.1/dist/chart.umd.min.js"></script>
<script src="https://cdn.jsdelivr.net/npm/marked@12.0.2/marked.min.js"></script>
<script src="https://cdn.jsdelivr.net/npm/dompurify@3.1.6/dist/purify.min.js"></script>
<style>
  :root { --bg:#f7f7f5; --text:#1f1f1f; --muted:#6b6b6b; --line:#e3e2de; --card:#ffffff; --accent:#1f6feb; }
  * { box-sizing:border-box; }
  html, body { margin:0; height:100%; background:var(--bg); color:var(--text);
    font-family: ui-sans-serif, -apple-system, "Segoe UI", Roboto, Helvetica, Arial, sans-serif; }
  header { position:sticky; top:0; z-index:5; display:flex; align-items:center; justify-content:space-between;
    padding:12px 20px; background:rgba(247,247,245,.92); backdrop-filter:blur(6px); border-bottom:1px solid var(--line); }
  header .title { font-weight:650; font-size:15px; }
  header .sub { color:var(--muted); font-size:12px; margin-left:8px; font-weight:400; }
  header button { border:1px solid var(--line); background:var(--card); border-radius:8px; padding:6px 12px;
    font-size:13px; cursor:pointer; color:var(--text); }
  header button:hover { background:#efefec; }
  main { max-width:780px; margin:0 auto; padding:24px 20px 190px; }
  .empty { text-align:center; margin-top:14vh; }
  .empty h1 { font-weight:600; font-size:28px; margin:0 0 6px; }
  .empty p { color:var(--muted); margin:0 0 26px; }
  .chips { display:grid; grid-template-columns:repeat(auto-fit,minmax(230px,1fr)); gap:10px; text-align:left; }
  .chip { border:1px solid var(--line); background:var(--card); border-radius:12px; padding:12px 14px;
    font-size:14px; cursor:pointer; line-height:1.35; }
  .chip:hover { border-color:#c9c8c3; background:#fcfcfb; }
  .chip small { display:block; color:var(--muted); margin-top:3px; font-size:12px; }
  .msg { margin:22px 0; line-height:1.6; font-size:15px; }
  .user { display:flex; justify-content:flex-end; }
  .user .bubble { background:#ebeae6; border-radius:18px; padding:10px 16px; max-width:80%; white-space:pre-wrap; }
  .assistant .body > :first-child { margin-top:0; }
  .assistant .body table { border-collapse:collapse; margin:10px 0; font-size:14px; }
  .assistant .body th, .assistant .body td { border:1px solid var(--line); padding:5px 10px; text-align:left; }
  .assistant .body th { background:#efeeea; }
  .assistant .body code { background:#efeeea; padding:1px 5px; border-radius:4px; font-size:13px; }
  .chart { background:var(--card); border:1px solid var(--line); border-radius:12px; padding:14px 16px 10px; margin:14px 0; }
  .chart .ctitle { font-weight:600; font-size:14px; margin-bottom:8px; display:flex; justify-content:space-between; }
  .chart .ctitle button { border:none; background:none; color:var(--muted); cursor:pointer; font-size:12px; }
  .chart .canvas-box { position:relative; height:300px; }
  details.steps { margin-top:10px; color:var(--muted); font-size:13px; }
  details.steps summary { cursor:pointer; }
  details.steps ol { margin:6px 0 0 0; padding-left:20px; }
  .meta { color:var(--muted); font-size:12px; margin-top:6px; }
  .error { background:#fdecea; color:#8a1c12; border:1px solid #f5c2bc; border-radius:10px; padding:10px 14px; }
  .thinking { color:var(--muted); font-size:14px; display:flex; align-items:center; gap:8px; }
  .dots span { display:inline-block; width:6px; height:6px; border-radius:50%; background:#9a9a96; margin-right:3px;
    animation:blink 1.2s infinite both; }
  .dots span:nth-child(2) { animation-delay:.2s; } .dots span:nth-child(3) { animation-delay:.4s; }
  @keyframes blink { 0%,80%,100% { opacity:.25 } 40% { opacity:1 } }
  .composer-wrap { position:fixed; left:0; right:0; bottom:0; padding:0 20px 14px;
    background:linear-gradient(to bottom, rgba(247,247,245,0), var(--bg) 30%); }
  .composer { max-width:780px; margin:0 auto; background:var(--card); border:1px solid #d6d5d0; border-radius:20px;
    box-shadow:0 2px 12px rgba(0,0,0,.06); padding:10px 10px 10px 16px; display:flex; align-items:flex-end; gap:8px; }
  .composer textarea { flex:1; border:none; outline:none; resize:none; font:inherit; font-size:15px; line-height:1.5;
    max-height:200px; min-height:26px; padding:4px 0; background:transparent; color:var(--text); }
  .composer button { width:36px; height:36px; border-radius:50%; border:none; background:var(--text); color:#fff;
    font-size:17px; cursor:pointer; flex:none; }
  .composer button:disabled { background:#c9c8c3; cursor:default; }
  .note { max-width:780px; margin:6px auto 0; text-align:center; color:var(--muted); font-size:11.5px; }
</style>
</head>
<body>
<header>
  <div class="title">RCM Assistant <span class="sub">gpt-6-luna · fictional clinic data</span></div>
  <button id="new">New chat</button>
</header>
<main id="chat"></main>
<div class="composer-wrap">
  <div class="composer">
    <textarea id="box" rows="1" placeholder="Ask about claims, denials, payers or a patient…"></textarea>
    <button id="send" title="Send">↑</button>
  </div>
  <div class="note">The assistant can make mistakes. All patients, claims and insurers here are made up for teaching.</div>
</div>
<script>
const SUGGESTIONS = [
  ["Which payer denies the most claims?", "Compare denial rates in a chart",
   "Which payer has the highest denial rate? Compare the denial rates of all payers in a chart."],
  ["How did our denial rate change month by month?", "A trend line for 2026",
   "How did our denial rate change month by month in 2026? Show it as a line chart."],
  ["What are the top denial reasons, and how do we fix them?", "Where the lost money is",
   "What are our top denial reasons by dollars lost, and how do we fix each one? Include a chart."],
  ["Why was Maria Gonzalez's claim denied?", "Uses the agent pipeline's work",
   "Why was Maria Gonzalez's claim denied, and what should the front desk do next time?"],
];
const chat = document.getElementById("chat"), box = document.getElementById("box"), sendBtn = document.getElementById("send");
let history = [], busy = false, chartCount = 0;

function esc(t) { return String(t).replace(/[&<>"']/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c])); }
function md(text) {
  if (window.marked && window.DOMPurify) return DOMPurify.sanitize(marked.parse(text));
  return "<p>" + esc(text).replace(/\n/g, "<br>") + "</p>";
}
function scrollDown() { window.scrollTo({top: document.body.scrollHeight, behavior: "smooth"}); }

function showEmpty() {
  chat.innerHTML = '<div class="empty"><h1>How can I help with your revenue cycle?</h1>' +
    '<p>Ask a question in plain English. Ask for a chart and one appears here.</p><div class="chips">' +
    SUGGESTIONS.map(s => '<div class="chip" data-q="' + esc(s[2]) + '">' + esc(s[0]) + '<small>' + esc(s[1]) + '</small></div>').join("") +
    '</div></div>';
  chat.querySelectorAll(".chip").forEach(c => c.onclick = () => send(c.dataset.q));
}

function addUser(text) {
  const d = document.createElement("div");
  d.className = "msg user"; d.innerHTML = '<div class="bubble">' + esc(text) + '</div>';
  chat.appendChild(d);
}

const PALETTE = ["#2f6fdf", "#e0782b", "#2a9d6f", "#c43d5e", "#7b5cd6", "#b8941f", "#3a9fbf", "#8a8a85"];
function fmt(v, kind) {
  if (v === null || v === undefined) return "";
  if (kind === "dollars") return "$" + Number(v).toLocaleString(undefined, {maximumFractionDigits: 0});
  if (kind === "percent") return Number(v).toLocaleString(undefined, {maximumFractionDigits: 1}) + "%";
  return Number(v).toLocaleString();
}
function drawChart(slot, spec) {
  const id = "c" + (++chartCount), kind = spec.value_format || "number";
  slot.className = "chart";
  slot.innerHTML = '<div class="ctitle"><span>' + esc(spec.title || "Chart") + '</span><button>Download PNG</button></div>' +
    '<div class="canvas-box"><canvas id="' + id + '"></canvas></div>';
  if (!window.Chart) { slot.querySelector(".canvas-box").innerHTML = '<div class="meta">Charts could not load (no internet access to the chart library).</div>'; return; }
  const t = spec.chart_type || "bar", round = t === "pie" || t === "doughnut";
  const series = (spec.series || []).slice(0, round ? 1 : 8);
  const datasets = series.map((s, i) => ({
    label: s.name, data: s.values,
    backgroundColor: round ? spec.labels.map((_, j) => PALETTE[j % PALETTE.length]) : PALETTE[i % PALETTE.length] + (t === "line" ? "" : "dd"),
    borderColor: round ? "#ffffff" : PALETTE[i % PALETTE.length], borderWidth: t === "line" ? 2.5 : 1,
    tension: 0, pointRadius: 3, borderRadius: round ? 0 : 4,
  }));
  const axis = (label, isValue) => ({ title: {display: !!label, text: label || ""}, grid: {color: "#ecebe7"},
    ticks: isValue ? {callback: v => fmt(v, kind)} : {}, stacked: t === "stacked_bar", beginAtZero: true });
  const horizontal = t === "horizontal_bar";
  const chart = new Chart(document.getElementById(id), {
    type: round ? t : (t === "line" ? "line" : "bar"),
    data: { labels: spec.labels, datasets },
    options: { responsive: true, maintainAspectRatio: false, indexAxis: horizontal ? "y" : "x",
      plugins: { legend: { display: round || datasets.length > 1, position: "bottom" },
        tooltip: { callbacks: { label: c => (c.dataset.label ? c.dataset.label + ": " : "") + fmt(c.raw, kind) } } },
      scales: round ? {} : (horizontal ? { x: axis(spec.y_label, true), y: axis(spec.x_label, false) }
                                       : { x: axis(spec.x_label, false), y: axis(spec.y_label, true) }) },
  });
  slot.querySelector("button").onclick = () => {
    const a = document.createElement("a"); a.href = chart.toBase64Image("image/png", 1);
    a.download = (spec.title || "chart").replace(/[^a-z0-9]+/gi, "_") + ".png"; a.click();
  };
}

function addAssistant(data) {
  const d = document.createElement("div");
  d.className = "msg assistant";
  const text = (data.answer || "").replace(/\[\[\s*chart\s*(\d+)\s*\]\]/gi, (_, n) => '<div class="chart-slot" data-n="' + n + '"></div>');
  d.innerHTML = '<div class="body">' + md(text) + '</div>';
  chat.appendChild(d);
  const placed = new Set();
  d.querySelectorAll(".chart-slot").forEach(slot => {
    const n = Number(slot.dataset.n), spec = (data.charts || [])[n - 1];
    if (spec && !placed.has(n)) { placed.add(n); drawChart(slot, spec); } else slot.remove();
  });
  (data.charts || []).forEach((spec, i) => {   // charts the answer forgot to place go at the end
    if (!placed.has(i + 1)) { const slot = document.createElement("div"); d.querySelector(".body").appendChild(slot); drawChart(slot, spec); }
  });
  if (data.steps && data.steps.length) {
    d.insertAdjacentHTML("beforeend", '<details class="steps"><summary>🔎 How I got this (' + data.steps.length +
      ' step' + (data.steps.length > 1 ? "s" : "") + ')</summary><ol>' + data.steps.map(s => '<li>' + esc(s.text) + '</li>').join("") + '</ol></details>');
  }
  d.insertAdjacentHTML("beforeend", '<div class="meta">cost $' + Number(data.cost || 0).toFixed(4) + '</div>');
  const titles = (data.charts || []).map((c, i) => "[chart " + (i + 1) + ": " + (c.title || "") + "]");
  history.push({role: "assistant", content: (data.answer || "").replace(/\[\[\s*chart\s*(\d+)\s*\]\]/gi, (_, n) => titles[n - 1] || "")});
}

async function send(text) {
  text = (text || "").trim();
  if (!text || busy) return;
  if (!history.length) chat.innerHTML = "";
  busy = true; sendBtn.disabled = true; box.value = ""; grow();
  addUser(text); history.push({role: "user", content: text});
  const wait = document.createElement("div");
  wait.className = "msg thinking"; wait.innerHTML = '<span class="dots"><span></span><span></span><span></span></span> Thinking and looking things up…';
  chat.appendChild(wait); scrollDown();
  try {
    const r = await fetch("api/chat", {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify({messages: history})});
    const data = await r.json();
    wait.remove();
    if (data.error) {
      history.pop();
      chat.insertAdjacentHTML("beforeend", '<div class="msg"><div class="error">' + esc(data.error) + '</div></div>');
    } else addAssistant(data);
  } catch (e) {
    wait.remove(); history.pop();
    chat.insertAdjacentHTML("beforeend", '<div class="msg"><div class="error">Lost the connection to the notebook. Is it still running? (' + esc(e.message) + ')</div></div>');
  }
  busy = false; sendBtn.disabled = false; box.focus(); scrollDown();
}

function grow() { box.style.height = "auto"; box.style.height = Math.min(box.scrollHeight, 200) + "px"; }
box.addEventListener("input", grow);
box.addEventListener("keydown", e => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); send(box.value); } });
sendBtn.onclick = () => send(box.value);
document.getElementById("new").onclick = () => { if (!busy) { history = []; showEmpty(); box.focus(); } };
showEmpty(); box.focus();
</script>
</body>
</html>
"""
