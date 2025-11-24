
import random
import cv2

import speech_recognition as sr
import streamlit as st

from deepface import DeepFace
from streamlit_webrtc import webrtc_streamer, VideoTransformerBase

# === Question Bank ===
QUESTION_BANK = {
    "Software Engineer": [
        "Tell me about a recent project you've worked on.",
        "Explain a technical challenge you faced.",
        "Describe OOP principles in your words.",
        "How do you debug complex code?",
        "Describe a time you collaborated in a team.",
    ],
    "Data Scientist": [
        "Describe a machine learning project you've handled.",
        "How do you handle data cleaning?",
        "Explain PCA with a real-life example.",
        "How do you evaluate model performance?",
        "What is overfitting and how do you fix it?",
    ],
    "HR": [
        "Tell me about yourself.",
        "Why are you interested in this role?",
        "How do you manage workplace conflict?",
        "What are your biggest strengths and weaknesses?",
        "Describe your long-term career vision.",
    ],
}

# === Offline Feedback Generator ===
def offline_feedback(question: str, answer: str):
    if not answer.strip():
        return {"score": 0, "summary": "No answer provided."}

    length = len(answer.split())
    score = min(10, max(1, int(length / 5 + random.randint(0, 3))))
    fluency = random.choice(["Good", "Average", "Excellent"])
    clarity = random.choice(["Clear", "Somewhat Clear", "Needs Work"])
    confidence = random.choice(["High", "Medium", "Low"])
    tips = random.choice([
        "Try structuring your answer better.",
        "Add more real-life examples next time.",
        "Focus on clarity and confidence.",
        "Good job! Keep it concise.",
    ])
    return {
        "score": score,
        "relevance": "Fair",
        "fluency": fluency,
        "clarity": clarity,
        "confidence": confidence,
        "summary": f"Your answer was {fluency.lower()} and {clarity.lower()}.",
        "tips": tips,
    }

# === Speech Recognition ===
def speech_to_text() -> str:
    recognizer = sr.Recognizer()
    try:
        with sr.Microphone() as source:
            st.info("Listening...")
            audio = recognizer.listen(source, phrase_time_limit=12)
        text = recognizer.recognize_google(audio)
        st.success(text)
        return text
    except Exception:
        st.warning("Couldn't understand audio.")
        return ""

# === Emotion Detection Class ===
class EmotionDetector(VideoTransformerBase):
    def transform(self, frame):
        img = frame.to_ndarray(format="bgr24")
        try:
            analysis = DeepFace.analyze(img, actions=["emotion"], enforce_detection=False)
            if isinstance(analysis, list):
                analysis = analysis[0]
            emotion = analysis.get("dominant_emotion", "")
            cv2.putText(
                img,
                f"Emotion: {emotion}",
                (30, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0),
                2,
                cv2.LINE_AA,
            )
        except Exception:
            pass
        return img

# === Streamlit UI ===
st.set_page_config(page_title=" AI Mock Interviewer", layout="wide")

st.markdown(
    """
    <style>
    .block-container { padding-top: 1.25rem; }
    .stButton>button { background-color: #0078FF; color: white; font-weight: 600; font-size: 18px; border-radius: 12px; }
    .stTextArea textarea { font-size: 16px; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title(" AI Mock Interviewer")
st.write("Simulate interview practice sessions with offline question generation, voice input, and emotion tracking.")

col1, col2 = st.columns([2, 1])

with col2:
    st.markdown("### 🎯 Interview Settings")
    role = st.selectbox("Choose Job Role", list(QUESTION_BANK.keys()))

    st.markdown("---")
    st.markdown("### 🎥 Facial Emotion Tracking")
    start_cam = st.checkbox("Activate Camera Feedback")

with col1:
    start_button = st.button("🎬 Start Interview")

# Session State
if "interview_started" not in st.session_state:
    st.session_state.interview_started = False
if "question_index" not in st.session_state:
    st.session_state.question_index = 0
if "questions" not in st.session_state:
    st.session_state.questions = []
if "feedback_log" not in st.session_state:
    st.session_state.feedback_log = []

# Start interview
if start_button:
    st.session_state.interview_started = True
    st.session_state.question_index = 0
    st.session_state.feedback_log = []
    st.session_state.questions = QUESTION_BANK[role]

# Interview flow
if st.session_state.interview_started:
    if st.session_state.question_index < len(st.session_state.questions):
        question = st.session_state.questions[st.session_state.question_index]
        st.markdown(f"### ❓ Question {st.session_state.question_index + 1}: {question}")

        use_voice = st.checkbox("Use voice to answer?")
        answer = ""
        if use_voice:
            if st.button("🎤 Speak Now"):
                answer = speech_to_text()
        else:
            answer = st.text_area(
                "Your Answer:", key=f"answer_{st.session_state.question_index}", height=140
            )

        if st.button("✅ Submit Answer"):
            if not answer.strip():
                st.warning("Please provide an answer before submitting.")
            else:
                with st.spinner("Analyzing answer..."):
                    feedback = offline_feedback(question, answer)
                    st.session_state.feedback_log.append((question, answer, feedback))
                    st.session_state.question_index += 1
    else:
        st.success("✅ Interview Completed!")
        st.subheader("📊 Feedback Summary")
        for i, (q, a, f) in enumerate(st.session_state.feedback_log):
            st.markdown(f"### Q{i+1}: {q}")
            with st.expander("Your Answer", expanded=False):
                st.write(a)
            with st.expander("AI Feedback", expanded=True):
                st.json(f)
            st.markdown("---")

# Emotion Detection
if start_cam:
    st.subheader("📹 Real-Time Emotion Detector")
    webrtc_streamer(key="emotion", video_processor_factory=EmotionDetector)
