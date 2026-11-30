"""
Simple RCM (Revenue Cycle Management) demo using OpenRouter.

Step 1: "Hello world" call -> the model says hello and introduces itself.
Step 2: Intake agent       -> turns a patient's phone call into structured JSON
                              for booking an appointment.

Run:  pip install requests  &&  python rcm_intake_demo.py
"""

import json

from utils import call_llm, intake_agent, save_json

# Paste your OpenRouter API key here, e.g. "sk-or-v1-..."
OPENROUTER_API_KEY = ""
MODEL = "z-ai/glm-5.3-flash"  # GLM 5.3 Flash (cheap); any OpenRouter model id works


# Step 1: hello world
def hello_world() -> None:
    reply = call_llm(
        [{"role": "user", "content": "Say hello world and introduce who you are."}],
        api_key=OPENROUTER_API_KEY,
        model=MODEL,
    )
    print("=== Hello world ===")
    print(reply)
    print()


# Step 2: a patient's phone call
PATIENT_CALL = """
Hi, yes, good morning, um, I'm calling because I'd like to see a doctor as soon
as possible. My name is Robert James Miller, that's Miller with two L's. I'm a
male, I'm 58 years old, my birthday is March 14th, 1967. So for the past two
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
"""


if __name__ == "__main__":
    hello_world()

    print("=== Intake agent output ===")
    record = intake_agent(PATIENT_CALL, api_key=OPENROUTER_API_KEY, model=MODEL)
    print(json.dumps(record, indent=2))
    save_json(record, "patient_intake.json")
