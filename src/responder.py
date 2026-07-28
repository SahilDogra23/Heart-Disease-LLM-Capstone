# Turn an analysis result into a warm, plain-English reply via the LLM.

import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

client = OpenAI(
    base_url="https://api.groq.com/openai/v1",
    api_key=os.getenv("GROQ_API_KEY"),
)

MODEL = "llama-3.3-70b-versatile"

READABLE = {
    "cp": "chest pain type", "trestbps": "resting blood pressure",
    "thalach": "maximum heart rate", "exang": "exercise-induced angina",
    "oldpeak": "ST depression (oldpeak)", "age": "age", "sex": "sex",
    "chol": "cholesterol", "fbs": "fasting blood sugar",
    "restecg": "resting ECG", "slope": "ST slope", "ca": "major vessels",
    "thal": "thalassemia result",
}


def generate_response(result):
    # Take the analyze() dict and return a natural-language reply string.
    if result["status"] == "out_of_scope":
        return (
            "I can only help estimate heart disease risk from health details "
            "like age, sex, chest pain, blood pressure, and cholesterol. "
            "Tell me about those and I'll give you an estimate."
        )

    if result["status"] == "incomplete":
        missing = [READABLE.get(k, k) for k in result["missing"]]
        system = (
            "You are a friendly health assistant. The user gave some but not "
            "all the details needed for a heart disease risk estimate. Warmly "
            "ask them to provide the missing details listed. Keep it short. "
            "Do not give a prediction."
        )
        user = f"Provided so far: {result['provided']}. Still needed: {missing}."
    else:
        pct = f"{result['probability']:.1%}"
        assumed = [READABLE.get(k, k) for k in result["assumed"]]
        system = (
            "You are a careful health assistant explaining a heart disease "
            "risk estimate from a trained model. State the probability clearly, "
            "explain in one or two sentences which provided factors typically "
            "influence heart disease risk, mention any assumed values plainly, "
            "and end with a brief reminder that this is not medical advice. "
            "Warm, clear, not alarming."
        )
        user = (
            f"Model probability of heart disease: {pct}. "
            f"Patient features: {result['features']}. "
            f"Values assumed with population defaults: {assumed}."
        )

    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        temperature=0.4,
    )
    return response.choices[0].message.content


if __name__ == "__main__":
    from src.interface import analyze
    for text in [
        "I'm a 60-year-old woman with atypical chest pain, resting BP 140, "
        "cholesterol 250, max heart rate 150, no exercise angina, oldpeak 1.5.",
        "I'm 45 and male with high cholesterol of 260.",
        "What's the weather like today?",
    ]:
        print(f"INPUT: {text}")
        print("REPLY:", generate_response(analyze(text)))