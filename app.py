import os
import json
import time
from dotenv import load_dotenv
from flask import Flask, render_template, request, jsonify
from google import genai
from google.genai import types, errors
from pydantic import BaseModel, Field

load_dotenv()

app = Flask(__name__)
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

MODELS_TO_TRY = [
    "gemini-3.5-flash-lite",
    "gemini-3.8-flash",
    "gemini-helium",
]

# Strict structured output schema
class EvaluationResult(BaseModel):
    score: int = Field(description="Score from 0 to 10")
    verdict: str = Field(description="Short 1-line summary (e.g., Pass, Needs Work, Strong)")
    weak_areas: list[str] = Field(description="Specific mistakes or missing points")
    step_by_step_fix: str = Field(description="Clear explanation and improved answer")
    next_question: str = Field(description="One targeted follow-up question to drill the weak spot")

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/evaluate", methods=["POST"])
def evaluate():
    data = request.get_json(silent=True) or {}
    question = (data.get("question") or "").strip()
    student_answer = (data.get("student_answer") or "").strip()
    exam_type = (data.get("exam_type") or "Campus Placement / Technical").strip()

    if not question or not student_answer:
        return jsonify({"error": "Please enter both a question and your answer."}), 400

    prompt = f"""
You are a strict, helpful exam evaluator for: {exam_type}.
Question: {question}
Student Answer: {student_answer}

Evaluate the student's answer objectively and return the exact schema requested.
"""

    last_error = None
    for model_name in MODELS_TO_TRY:
        for attempt in range(2):  # Try each model up to 2 times
            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        temperature=0,
                        response_mime_type="application/json",
                        response_schema=EvaluationResult,
                    ),
                )
                result = json.loads(response.text)
                result["model_used"] = model_name
                return jsonify(result)
            except errors.APIError as e:
                last_error = e
                # Only retry/fallback on 503 (overloaded) or 429 (rate limit)
                if getattr(e, "code", None) in (503, 429):
                    time.sleep(1.5 * (attempt + 1))
                    continue
                break
            except Exception as e:
                last_error = e
                break

    return jsonify({"error": f"All models are currently busy. Please try again in a few seconds. ({last_error})"}), 503

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)