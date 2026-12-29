import os
from dotenv import load_dotenv
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

load_dotenv()

client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

# 1. Strict structured output schema
class EvaluationResult(BaseModel):
    score: int = Field(description="Score from 0 to 10")
    verdict: str = Field(description="Short 1-line summary (e.g., Pass, Needs Work, Strong)")
    weak_areas: list[str] = Field(description="Specific mistakes or missing points")
    step_by_step_fix: str = Field(description="Clear explanation and improved answer")
    next_question: str = Field(description="One targeted follow-up question to drill the weak spot")

# 2. Sample test input (swap this with any exam/interview question)
question = "What is the difference between '==' and 'is' in Python?"
student_answer = "Both are used to compare variables in Python and return True if they have the same value."

prompt = f"""
You are a strict, helpful exam evaluator.
Question: {question}
Student Answer: {student_answer}

Evaluate the student's answer objectively and return the exact schema requested.
"""

# 3. Call Gemini 3.5 Flash-Lite with Pydantic schema
response = client.models.generate_content(
    model="gemini-3.5-flash-lite",
    contents=prompt,
    config=types.GenerateContentConfig(
        temperature=0,
        response_mime_type="application/json",
        response_schema=EvaluationResult,
    ),
)

# Print validated JSON output
print(response.text)