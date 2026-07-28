"""Parse a natural-language description into the model's feature dictionary."""

import os
import json
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

client = OpenAI(
    base_url="https://api.groq.com/openai/v1",
    api_key=os.getenv("GROQ_API_KEY"),
)

MODEL = "llama-3.3-70b-versatile"

# The contract between the LLM and your model: every field, its meaning,
# and its valid values. The LLM reads this to know what to extract.
FEATURE_SCHEMA = """
age: age in years (number)
sex: 1 = male, 0 = female
cp: chest pain type. 0 = typical angina, 1 = atypical angina, 2 = non-anginal pain, 3 = asymptomatic
trestbps: resting blood pressure in mm Hg (number)
chol: serum cholesterol in mg/dl (number)
fbs: fasting blood sugar > 120 mg/dl. 1 = true, 0 = false
restecg: resting ECG. 0 = normal, 1 = ST-T abnormality, 2 = left ventricular hypertrophy
thalach: maximum heart rate achieved (number)
exang: exercise-induced angina. 1 = yes, 0 = no
oldpeak: ST depression induced by exercise (number)
slope: slope of peak exercise ST segment. 0 = upsloping, 1 = flat, 2 = downsloping
ca: number of major vessels colored by fluoroscopy (0 to 3)
thal: 1 = normal, 2 = fixed defect, 3 = reversible defect
"""

FEATURE_KEYS = [
    "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
    "thalach", "exang", "oldpeak", "slope", "ca", "thal",
]


def parse_input(user_text):
    """Turn a natural-language sentence into a dict of the 13 features.

    Any feature the user did not mention is returned as None, never guessed.
    """
    system_prompt = (
        "You extract heart-disease risk features from a user's message. "
        "Here are the features and their valid values:\n"
        f"{FEATURE_SCHEMA}\n"
        "Return a JSON object with exactly these keys: "
        f"{', '.join(FEATURE_KEYS)}. "
        "Use the numeric encodings above. If the user did not mention a "
        "feature, set its value to null. Never guess or invent a value. "
        "Return only the JSON object."
    )

    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_text},
        ],
        response_format={"type": "json_object"},  # force valid JSON back
        temperature=0,  # deterministic extraction, no creativity
    )

    raw = response.choices[0].message.content
    parsed = json.loads(raw)

    # normalize: make sure every expected key exists, missing ones become None
    return {key: parsed.get(key) for key in FEATURE_KEYS}


if __name__ == "__main__":
    # quick manual try-out
    sample = "I'm a 55-year-old man with asymptomatic chest pain and cholesterol around 240."
    result = parse_input(sample)
    for k, v in result.items():
        print(f"  {k}: {v}")