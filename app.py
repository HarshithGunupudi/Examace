import os
import json
import time
import hmac
import hashlib
from dotenv import load_dotenv
from flask import Flask, render_template, request, jsonify, session, redirect, url_for
from authlib.integrations.flask_client import OAuth
from google import genai
from google.genai import types, errors
from pydantic import BaseModel, Field

load_dotenv()

from werkzeug.middleware.proxy_fix import ProxyFix

app = Flask(__name__)
app.wsgi_app = ProxyFix(app.wsgi_app, x_proto=1, x_host=1)
app.secret_key = os.getenv("SECRET_KEY", "examace-dev-secret-key")
app.config.update(
    SESSION_COOKIE_SECURE=True,
    SESSION_COOKIE_SAMESITE="Lax",
    SESSION_COOKIE_HTTPONLY=True,
    MAX_CONTENT_LENGTH=5 * 1024 * 1024,
)

# Google OAuth setup
oauth = OAuth(app)
google = oauth.register(
    name="google",
    client_id=os.getenv("GOOGLE_CLIENT_ID"),
    client_secret=os.getenv("GOOGLE_CLIENT_SECRET"),
    server_metadata_url="https://accounts.google.com/.well-known/openid-configuration",
    client_kwargs={"scope": "openid email profile"},
)

client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

# Razorpay setup (optional until you add keys to .env & Render)
RAZORPAY_KEY_ID = os.getenv("RAZORPAY_KEY_ID", "")
RAZORPAY_KEY_SECRET = os.getenv("RAZORPAY_KEY_SECRET", "")
razorpay_client = None
if RAZORPAY_KEY_ID and RAZORPAY_KEY_SECRET:
    import razorpay
    razorpay_client = razorpay.Client(auth=(RAZORPAY_KEY_ID, RAZORPAY_KEY_SECRET))

MODELS_TO_TRY = [
    "gemini-3.5-flash-lite",
    "gemini-3.8-flash",
    "gemini-helium",
]

PLANS = {
    "exam_pass": {"amount": 29900, "label": "Exam Pass (Unlimited 30 Days)"},  # ₹299 in paise
    "credit_pack": {"amount": 9900, "label": "50-Check Credit Pack"},         # ₹99 in paise
}


class RubricScores(BaseModel):
    accuracy: int = Field(description="Score from 0 to 10 for factual/technical accuracy")
    clarity: int = Field(description="Score from 0 to 10 for structure and clarity")
    completeness: int = Field(description="Score from 0 to 10 for covering all key points")


class EvaluationResult(BaseModel):
    score: int = Field(description="Overall score from 0 to 10")
    verdict: str = Field(description="Short 1-line verdict (e.g., Needs Work, Solid Pass, Exam Ready)")
    rubric: RubricScores
    weak_areas: list[str] = Field(description="Specific mistakes or missing points")
    step_by_step_fix: str = Field(description="Clear explanation and an exam-ready improved answer")
    next_question: str = Field(description="One targeted follow-up question to drill the weak spot")


class DoubtAnswer(BaseModel):
    title: str = Field(description="Short 4-7 word concept title")
    answer: str = Field(description="Clear answer following the requested mode and language")
    key_points: list[str] = Field(description="3-5 crisp exam-ready bullet points to remember")
    practice_question: str = Field(description="One follow-up question the student can try in the Answer Grader")


def call_gemini_json(contents, schema):
    last_error = None
    for model_name in MODELS_TO_TRY:
        for attempt in range(2):
            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=contents,
                    config=types.GenerateContentConfig(
                        temperature=0 if schema == EvaluationResult else 0.3,
                        response_mime_type="application/json",
                        response_schema=schema,
                    ),
                )
                result = json.loads(response.text)
                result["model_used"] = model_name
                return result, None
            except errors.APIError as e:
                last_error = e
                if getattr(e, "code", None) in (503, 429):
                    time.sleep(1.5 * (attempt + 1))
                    continue
                break
            except Exception as e:
                last_error = e
                break
    return None, str(last_error)


@app.route("/login")
def login():
    redirect_uri = url_for("auth_callback", _external=True, _scheme="https")
    return google.authorize_redirect(redirect_uri)


@app.route("/auth/callback")
def auth_callback():
    try:
        token = google.authorize_access_token()
        user_info = token.get("userinfo") or google.userinfo()
        if user_info:
            session["user"] = {
                "email": user_info["email"],
                "name": user_info.get("name", "Student"),
                "picture": user_info.get("picture", ""),
            }
        return redirect("/")
    except Exception as e:
        print(f"[AUTH_ERROR] {repr(e)}")
        return f"<h3>Login Error:</h3><pre>{e}</pre><br><a href='/login'>Try again</a>", 500


@app.route("/logout")
def logout():
    session.pop("user", None)
    return redirect("/")


@app.route("/api/me")
def api_me():
    return jsonify(session.get("user") or {})


@app.route("/")
def index():
    print(f"[VISIT] Home opened from {request.remote_addr}")
    return render_template("index.html", razorpay_key_id=RAZORPAY_KEY_ID)


@app.route("/evaluate", methods=["POST"])
def evaluate():
    if request.content_type and "multipart/form-data" in request.content_type:
        exam_type = (request.form.get("exam_type") or "Campus Placement / Technical Interview").strip()
        question = (request.form.get("question") or "").strip()
        student_answer = (request.form.get("student_answer") or "").strip()
        image_file = request.files.get("image")
    else:
        data = request.get_json(silent=True) or {}
        exam_type = (data.get("exam_type") or "Campus Placement / Technical Interview").strip()
        question = (data.get("question") or "").strip()
        student_answer = (data.get("student_answer") or "").strip()
        image_file = None

    has_image = image_file and image_file.filename != ""
    print(f"[EVAL] Track={exam_type} | HasImage={has_image}")

    if not question and not has_image:
        return jsonify({"error": "Please enter a question or upload a photo of it."}), 400
    if not student_answer and not has_image:
        return jsonify({"error": "Please enter your answer (or upload a photo of your written answer)."}), 400

    prompt = f"""
You are a strict, encouraging exam evaluator for: {exam_type}.
Question: {question or "(Read the question from the attached image.)"}
Student Answer: {student_answer or "(Read the student's answer from the attached image.)"}

Grade objectively using the exact rubric and JSON schema requested.
"""
    contents = [prompt]
    if has_image:
        contents.append(types.Part.from_bytes(data=image_file.read(), mime_type=image_file.mimetype or "image/jpeg"))

    result, err = call_gemini_json(contents, EvaluationResult)
    if err:
        return jsonify({"error": f"All models are currently busy. Please try again in a few seconds. ({err})"}), 503
    return jsonify(result)


@app.route("/ask", methods=["POST"])
def ask():
    data = request.get_json(silent=True) or {}
    question = (data.get("question") or "").strip()
    exam_type = (data.get("exam_type") or "Campus Placement / Technical Interview").strip()
    mode = (data.get("mode") or "explain").strip()
    language = (data.get("language") or "English").strip()

    if not question:
        return jsonify({"error": "Please type a question or doubt first."}), 400

    print(f"[ASK] Track={exam_type} | Mode={mode} | Lang={language}")

    mode_instructions = {
        "explain": (
            "Give a rich, in-depth, detailed explanation (do NOT write a short 4-5 line paragraph). "
            "Break it down clearly with:\n"
            "1. Simple Overview (plain words)\n"
            "2. Step-by-Step Deep Dive (cover every part thoroughly)\n"
            "3. Real-Life Example or Analogy\n"
            "4. Common Mistake to Avoid\n"
            "5. Quick Revision Points"
        ),
        "hint": (
            "Do NOT reveal the final answer directly. Give 3-4 progressive, structured hints "
            "guiding the student on the concept, formula, and first step."
        ),
        "exam_ready": (
            "Write a comprehensive, full-marks exam-ready answer structured clearly with:\n"
            "1. Definition / Core Concept\n"
            "2. Detailed Explanation / Steps\n"
            "3. Worked Example or Code Snippet\n"
            "4. Key Takeaways for 5-mark / 10-mark answers."
        ),
    }.get(mode, "Give a rich, in-depth step-by-step explanation with examples.")

    prompt = f"""
You are an expert tutor for Indian students preparing for: {exam_type}.
Student Question / Doubt: {question}
Mode: {mode_instructions}
Language: Respond in {language} (keep technical keywords in English even if Telugu is selected).

Formatting rule: Be thorough and detailed — avoid overly brief 4-5 line summaries.
Return the exact JSON schema requested.
"""
    result, err = call_gemini_json([prompt], DoubtAnswer)
    if err:
        return jsonify({"error": f"All models are currently busy. Please try again in a few seconds. ({err})"}), 503
    return jsonify(result)


@app.route("/create-order", methods=["POST"])
def create_order():
    if not razorpay_client:
        return jsonify({"error": "Razorpay keys not configured yet. Add RAZORPAY_KEY_ID and RAZORPAY_KEY_SECRET in .env / Render."}), 503

    data = request.get_json(silent=True) or {}
    plan_id = data.get("plan_id", "exam_pass")
    plan = PLANS.get(plan_id)
    if not plan:
        return jsonify({"error": "Invalid plan selected."}), 400

    order = razorpay_client.order.create({
        "amount": plan["amount"],
        "currency": "INR",
        "payment_capture": 1,
        "notes": {"plan_id": plan_id, "label": plan["label"]},
    })
    return jsonify({
        "order_id": order["id"],
        "amount": order["amount"],
        "currency": order["currency"],
        "key_id": RAZORPAY_KEY_ID,
        "label": plan["label"],
    })


@app.route("/verify-payment", methods=["POST"])
def verify_payment():
    if not RAZORPAY_KEY_SECRET:
        return jsonify({"error": "Payment secret not configured."}), 503

    data = request.get_json(silent=True) or {}
    order_id = data.get("razorpay_order_id", "")
    payment_id = data.get("razorpay_payment_id", "")
    signature = data.get("razorpay_signature", "")

    generated = hmac.new(
        RAZORPAY_KEY_SECRET.encode("utf-8"),
        f"{order_id}|{payment_id}".encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()

    if hmac.compare_digest(generated, signature):
        print(f"[PAYMENT_VERIFIED] order={order_id} payment={payment_id}")
        return jsonify({"status": "verified", "payment_id": payment_id})
    return jsonify({"error": "Payment signature verification failed."}), 400


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)