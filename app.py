import streamlit as st
import os
import xml.etree.ElementTree as ET
import re
import numpy as np
from sentence_transformers import SentenceTransformer
import google.generativeai as genai

# ================== API ==================
genai.configure(api_key="YOUR_NEW_API_KEY")
gemini_model = genai.GenerativeModel("gemini-1.5-flash")

# ================== PAGE ==================
st.set_page_config(page_title="Pruthvi AI", page_icon="🌍", layout="wide")

# ================== MODEL ==================
@st.cache_resource
def load_model():
    return SentenceTransformer("all-MiniLM-L6-v2")

model = load_model()

# ================== CLEAN ==================
def clean_text(text):
    if not text:
        return ""
    text = re.sub(r"<.*?>", "", text)
    text = text.replace("\n", " ").replace("\r", " ")
    text = re.sub(r"\s+", " ", text)
    return text.strip()

# ================== LANGUAGE DETECTION ==================
def detect_lang(text):
    t = text.strip().lower()

    if re.search(r"[\u0900-\u097F]", text):
        marathi_words = ["काय", "आहे", "नाही", "मला", "तुम्ही", "मराठी", "ताप"]
        if any(word in text for word in marathi_words):
            return "mr"
        return "hi"

    roman_marathi = ["marathi", "tumhi", "kay", "ahe", "nahi", "mala", "sanga"]
    if any(word in t for word in roman_marathi):
        return "mr"

    roman_hindi = ["hindi", "kya", "kaise", "mujhe", "mera", "bukhar", "dawai", "hai"]
    if any(word in t for word in roman_hindi):
        return "hi"

    spanish_words = ["hola", "gracias", "adios", "fiebre", "dolor", "salud", "síntomas"]
    if any(word in t for word in spanish_words):
        return "es"

    return "en"

# ================== SIMPLE CHAT ==================
def get_simple_reply(text_lower, lang):
    simple_map = {
        "en": {
            "hi": "Hello! 😊 How can I help you today?",
            "hello": "Hello! 😊 How can I help you today?",
            "how are you": "I'm doing great! 😄 How can I help you?",
            "bye": "Goodbye! 👋 Take care.",
            "thanks": "You're welcome! 😊",
            "thank you": "You're welcome! 😊",
        },
        "hi": {
            "hi": "नमस्ते! 😊 मैं आपकी कैसे मदद कर सकता हूँ?",
            "hello": "नमस्ते! 😊 मैं आपकी कैसे मदद कर सकता हूँ?",
            "how are you": "मैं ठीक हूँ 😊 आप कैसे हैं?",
            "bye": "अलविदा! 👋 अपना ध्यान रखिए।",
            "thanks": "आपका स्वागत है! 😊",
            "thank you": "आपका स्वागत है! 😊",
        },
        "mr": {
            "hi": "नमस्कार! 😊 मी तुमची कशी मदत करू?",
            "hello": "नमस्कार! 😊 मी तुमची कशी मदत करू?",
            "how are you": "मी छान आहे 😊 तुम्ही कसे आहात?",
            "bye": "निघतो! 👋 काळजी घ्या.",
            "thanks": "स्वागत आहे! 😊",
            "thank you": "स्वागत आहे! 😊",
        },
        "es": {
            "hi": "¡Hola! 😊 ¿Cómo puedo ayudarte hoy?",
            "hello": "¡Hola! 😊 ¿Cómo puedo ayudarte hoy?",
            "how are you": "¡Estoy bien! 😊 ¿Y tú?",
            "bye": "¡Adiós! 👋 Cuídate.",
            "thanks": "¡De nada! 😊",
            "thank you": "¡De nada! 😊",
        },
    }

    lang_map = simple_map.get(lang, simple_map["en"])

    if text_lower in lang_map:
        return lang_map[text_lower]

    if "how are you" in text_lower:
        return lang_map["how are you"]

    if "bye" in text_lower:
        return lang_map["bye"]

    if "thank" in text_lower:
        return lang_map["thanks"]

    return None

# ================== CSS ==================
st.markdown("""
<style>
.stApp {
    background: linear-gradient(rgba(10,15,35,0.85), rgba(10,15,35,0.85)),
    url("https://images.unsplash.com/photo-1462331940025-496dfbfc7564");
    background-size: cover;
}
header, #MainMenu, footer {
    visibility: hidden;
}
.logo {
    font-size: 40px;
    font-weight: bold;
    color: #60a5fa;
}
.stTextInput input {
    border-radius: 25px;
    padding: 12px;
}
.bot {
    color: white;
    margin-top: 10px;
    font-size: 17px;
    line-height: 1.6;
}
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="logo">🌍 Pruthvi AI</div>', unsafe_allow_html=True)

# ================== LOAD MEDICAL DATA ==================
@st.cache_resource
def load_medical_index():
    medical_data = []
    questions = []

    base_path = "MedQuAD-master"
    per_folder_limit = 120
    total_limit = 2000

    if not os.path.exists(base_path):
        return medical_data, questions, np.array([])

    total_count = 0

    for folder_name in os.listdir(base_path):
        folder_path = os.path.join(base_path, folder_name)

        if not os.path.isdir(folder_path):
            continue

        folder_count = 0

        for file in os.listdir(folder_path):
            if not file.endswith(".xml"):
                continue

            file_path = os.path.join(folder_path, file)

            try:
                tree = ET.parse(file_path)
                root = tree.getroot()

                for qa in root.findall(".//QAPair"):
                    q_elem = qa.find("Question")
                    a_elem = qa.find("Answer")

                    q = q_elem.text if q_elem is not None else None
                    a = a_elem.text if a_elem is not None else None

                    if q and a:
                        q = clean_text(q)
                        a = clean_text(a)

                        if q and a:
                            medical_data.append({"q": q, "a": a})
                            questions.append(q)
                            folder_count += 1
                            total_count += 1

                    if folder_count >= per_folder_limit or total_count >= total_limit:
                        break

            except Exception:
                continue

            if folder_count >= per_folder_limit or total_count >= total_limit:
                break

        if total_count >= total_limit:
            break

    if questions:
        embeddings = model.encode(
            questions,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False
        )
    else:
        embeddings = np.array([])

    return medical_data, questions, embeddings

medical_data, questions, medical_embeddings = load_medical_index()

# ================== SEARCH ==================
def search_best(user_input):
    if len(questions) == 0 or medical_embeddings.size == 0:
        return -1, -1.0

    query_embedding = model.encode(
        [user_input],
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False
    )[0]

    scores = np.dot(medical_embeddings, query_embedding)

    best_idx = int(np.argmax(scores))
    best_score = float(scores[best_idx])

    return best_idx, best_score

# ================== GEMINI ==================
def gemini_reply(text, lang="en"):
    prompts = {
        "en": (
            "Reply only in English. Give a short, safe, clear medical answer. "
            "If needed, include simple home-care advice and when to see a doctor.\n"
            f"User: {text}"
        ),
        "hi": (
            "Reply only in Hindi. Give a short, safe, clear medical answer. "
            "अगर ज़रूरत हो तो घर पर क्या करें और कब डॉक्टर को दिखाएँ, यह भी बताओ।\n"
            f"User: {text}"
        ),
        "mr": (
            "Reply only in Marathi. Give a short, safe, clear medical answer. "
            "गरज असल्यास घरच्या घरी काय करावे आणि डॉक्टरांना कधी भेटावे तेही सांगा.\n"
            f"User: {text}"
        ),
        "es": (
            "Reply only in Spanish. Give a short, safe, clear medical answer.\n"
            f"User: {text}"
        ),
    }

    try:
        response = gemini_model.generate_content(prompts.get(lang, prompts["en"]))
        return response.text.strip()
    except Exception:
        fallback = {
            "en": "I could not find an exact answer. Please ask in a simpler medical sentence.",
            "hi": "मुझे exact answer नहीं मिला। कृपया सवाल थोड़ा आसान तरीके से लिखें।",
            "mr": "मला exact answer सापडला नाही. कृपया प्रश्न थोडा सोप्या पद्धतीने विचारा.",
            "es": "No pude encontrar una respuesta exacta. Intenta escribir la pregunta de forma más simple.",
        }
        return fallback.get(lang, fallback["en"])

# ================== TRANSLATE MEDICAL ANSWER ==================
def translate_medical_answer(answer, lang):
    if lang == "en":
        return answer

    prompts = {
        "hi": f"Translate this medical answer into simple Hindi only. Do not add extra facts.\nAnswer: {answer}",
        "mr": f"Translate this medical answer into simple Marathi only. Do not add extra facts.\nAnswer: {answer}",
        "es": f"Translate this medical answer into simple Spanish only. Do not add extra facts.\nAnswer: {answer}",
    }

    try:
        response = gemini_model.generate_content(prompts[lang])
        return response.text.strip()
    except Exception:
        return answer

# ================== RESPONSE ==================
def generate_response(text):
    lang = detect_lang(text)
    text_lower = text.strip().lower()

    simple_reply = get_simple_reply(text_lower, lang)
    if simple_reply:
        return simple_reply

    idx, score = search_best(text)

    if idx != -1 and score > 0.35:
        answer = medical_data[idx]["a"][:500]
        translated = translate_medical_answer(answer, lang)
        return "🩺 " + translated

    return gemini_reply(text, lang)

# ================== SESSION ==================
if "chat" not in st.session_state:
    st.session_state.chat = []

# ================== SEND ==================
def send_message():
    user_input = st.session_state.input_box

    if user_input.strip():
        with st.spinner("🤖 Thinking..."):
            reply = generate_response(user_input)

        st.session_state.chat.append(reply)
        st.session_state.input_box = ""

# ================== INPUT ==================
col1, col2 = st.columns([9, 1])

with col1:
    st.text_input(
        "",
        placeholder="Type your message...",
        key="input_box",
        on_change=send_message
    )

with col2:
    if st.button("🚀"):
        send_message()

# ================== DISPLAY ==================
for msg in st.session_state.chat[::-1]:
    st.markdown(f'<div class="bot">🌍 {msg}</div>', unsafe_allow_html=True)