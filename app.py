from flask import Flask, render_template, request, jsonify, redirect, url_for, session, send_file
import os
import io
import traceback
import time
import random
import requests
from urllib.parse import quote
from threading import Lock

from deep_translator import GoogleTranslator
from fpdf import FPDF

import database  # FIXED database.py with absolute path

# ---------------- APP SETUP ----------------
app = Flask(__name__)
app.secret_key = os.environ.get("SECRET_KEY", "demo-only-change-this-secret")

DATA_DIR = os.environ.get("DATA_DIR", "/tmp/transcribeflow-data")
os.makedirs(DATA_DIR, exist_ok=True)
UPLOAD_FOLDER = os.path.join(DATA_DIR, "uploads")
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

ALLOWED_EXTENSIONS = {"mp3", "wav"}


# Initialize database (ONE TIME, ONE DB)
database.init_db()

# ---------------- FREE DEMO MODE ----------------
# Whisper and BART are deliberately not loaded on Render Free (512 MB RAM).
DEMO_TRANSCRIPT = ("Welcome to TranscribeFlow. This is a demonstration of the audio "
    "transcription workflow. In a full AI deployment, speech recognition would "
    "convert the uploaded recording into editable text. Users could then translate "
    "the transcript and download the result as a TXT or PDF file. This sample text "
    "demonstrates the interface only; it is not a transcription of your audio.")
DEMO_SUMMARY = ("This is a TranscribeFlow demonstration. It shows how audio transcripts "
    "can be displayed, translated, and exported. The displayed content is sample "
    "text, not an AI-generated summary of the uploaded recording.")

# ---------------- HELPERS ----------------
def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS

def generate_summary(text):
    return DEMO_SUMMARY

# ---------------- AUTH ROUTES ----------------
@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        email = request.form["email"].strip().lower()
        password = request.form["password"].strip()

        conn = database.get_db()
        user = conn.execute(
            "SELECT * FROM users WHERE email=?",
            (email,)
        ).fetchone()
        conn.close()

        if not user:
            return render_template("login.html", error="Email not registered")

        if user["password"] != password:
            return render_template("login.html", error="Incorrect password")

        session["user"] = email
        return redirect(url_for("index"))

    return render_template("login.html")

@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        email = request.form["email"].strip().lower()
        password = request.form["password"].strip()

        conn = database.get_db()

        existing = conn.execute(
            "SELECT * FROM users WHERE email=?",
            (email,)
        ).fetchone()

        if existing:
            conn.close()
            return render_template("reg.html", error="Email already exists")

        conn.execute(
            "INSERT INTO users (email, password) VALUES (?, ?)",
            (email, password)
        )
        conn.commit()
        conn.close()

        return redirect(url_for("login"))

    return render_template("reg.html")

@app.route("/forgot", methods=["GET", "POST"])
def forgot():
    if request.method == "POST":
        email = request.form["email"].strip().lower()

        conn = database.get_db()
        user = conn.execute(
            "SELECT * FROM users WHERE email=?",
            (email,)
        ).fetchone()
        conn.close()

        if user:
            return render_template("forgotpass.html", success="Password reset link sent (demo)")
        else:
            return render_template("forgotpass.html", error="Email not registered")

    return render_template("forgotpass.html")

@app.route("/logout")
def logout():
    session.pop("user", None)
    return redirect(url_for("login"))

# ---------------- MAIN APP ----------------
@app.route("/", methods=["GET", "POST"])
def index():
    if "user" not in session:
        return redirect(url_for("login"))

    if request.method == "GET":
        return render_template("index.html")

    try:
        if "audio" not in request.files:
            return jsonify({"error": "No file selected"})

        file = request.files["audio"]

        if file.filename == "":
            return jsonify({"error": "No file selected"})

        if not allowed_file(file.filename):
            return jsonify({"error": "Only MP3 or WAV files allowed"})

        # Demo mode validates the selected file but does not run heavy local AI models.
        if file.content_length and file.content_length > 15 * 1024 * 1024:
            return jsonify({"error": "Please upload an audio file smaller than 15 MB."}), 413

        return jsonify({
            "transcript": DEMO_TRANSCRIPT,
            "summary": DEMO_SUMMARY,
            "demo": True,
            "notice": "Demo mode: this is sample text, not a transcription of your audio."
        })

    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": str(e)})

# ---------------- TRANSLATION ----------------
# Free, no-API-key translation fallbacks. The UI and all other app features
# are intentionally left unchanged.
TRANSLATE_CHUNK_SIZE = 900
TRANSLATE_DELAY_SECONDS = 1.2
TRANSLATION_LOCK = Lock()

LINGVA_INSTANCES = [
    "https://lingva.ml",
    "https://lingva.garudalinux.org",
]

def split_translation_text(text, max_chars=TRANSLATE_CHUNK_SIZE):
    """Split long text at paragraph/sentence/word boundaries."""
    text = (text or "").strip()
    if not text:
        return []

    chunks = []
    while len(text) > max_chars:
        cut = text.rfind("\n", 0, max_chars)
        if cut < max_chars // 2:
            cut = text.rfind(". ", 0, max_chars)
        if cut < max_chars // 2:
            cut = text.rfind(" ", 0, max_chars)
        if cut < 1:
            cut = max_chars
        else:
            cut += 1
        chunks.append(text[:cut].strip())
        text = text[cut:].strip()

    if text:
        chunks.append(text)
    return chunks

def translate_chunk_lingva(chunk, target_lang):
    """Try public Lingva instances without requiring an API key."""
    encoded = quote(chunk, safe="")
    for base_url in LINGVA_INSTANCES:
        try:
            response = requests.get(
                f"{base_url}/api/v1/auto/{target_lang}/{encoded}",
                timeout=(5, 20),
                headers={"User-Agent": "Mozilla/5.0 TranscribeFlow/1.0"}
            )
            response.raise_for_status()
            translated = response.json().get("translation")
            if isinstance(translated, str) and translated.strip():
                return translated.strip()
        except (requests.RequestException, ValueError, AttributeError):
            continue
    return None

def translate_chunk_google_web(chunk, target_lang):
    """
    Use Google's free web translation endpoint directly.
    This avoids depending only on deep-translator's wrapper.
    """
    response = requests.get(
        "https://translate.googleapis.com/translate_a/single",
        params={
            "client": "gtx",
            "sl": "auto",
            "tl": target_lang,
            "dt": "t",
            "q": chunk
        },
        timeout=(8, 25),
        headers={"User-Agent": "Mozilla/5.0"}
    )
    response.raise_for_status()
    payload = response.json()

    # Google returns translated text in payload[0][i][0].
    translated = "".join(
        part[0]
        for part in payload[0]
        if isinstance(part, list) and part and isinstance(part[0], str)
    )
    return translated.strip() or None

def translate_chunk_google_library(chunk, target_lang):
    """Last free fallback through deep-translator."""
    translated = GoogleTranslator(source="auto", target=target_lang).translate(chunk)
    return translated.strip() if isinstance(translated, str) and translated.strip() else None

def translate_one_chunk(chunk, target_lang):
    """Try independent free endpoints in order; no API key is needed."""
    translated = translate_chunk_lingva(chunk, target_lang)
    if translated:
        return translated

    # Retry the direct Google endpoint gently in case of a temporary network error.
    for attempt in range(2):
        try:
            translated = translate_chunk_google_web(chunk, target_lang)
            if translated:
                return translated
        except (requests.RequestException, ValueError, TypeError, IndexError, KeyError):
            if attempt == 0:
                time.sleep(1.5)

    try:
        return translate_chunk_google_library(chunk, target_lang)
    except Exception:
        return None

def translate_with_retry(text, target_lang):
    chunks = split_translation_text(text)
    if not chunks:
        return ""

    translated_chunks = []

    # Serialize requests and pace them to reduce rate limiting.
    with TRANSLATION_LOCK:
        for index, chunk in enumerate(chunks):
            translated = translate_one_chunk(chunk, target_lang)

            if not translated:
                raise RuntimeError(
                    "Free translation services are temporarily unavailable or "
                    "rate-limited. Please wait 1-2 minutes and try again."
                )

            translated_chunks.append(translated)
            if index < len(chunks) - 1:
                time.sleep(TRANSLATE_DELAY_SECONDS)

    return "\n".join(translated_chunks)

@app.route("/translate", methods=["POST"])
def translate_text():
    data = request.get_json(silent=True) or {}
    content = data.get("content", "")
    lang = data.get("lang", "en")

    if not isinstance(content, str) or not content.strip():
        return jsonify({"error": "There is no text to translate."}), 400

    if lang == "en":
        return jsonify({"translated": content})

    try:
        translated = translate_with_retry(content, lang)
        return jsonify({"translated": translated})
    except Exception as exc:
        app.logger.warning("Translation failed: %s", exc)
        return jsonify({
            "error": str(exc) or "Translation service is temporarily unavailable."
        }), 503

# ---------------- DOWNLOAD TXT ----------------
@app.route("/download/txt", methods=["GET", "POST"])
def download_txt():
    # Keep existing GET links working; also accept POST for longer transcripts.
    data = request.get_json(silent=True) if request.is_json else None
    data = data or request.form or request.args

    content = data.get("content", "")
    type_file = data.get("type", "transcript")
    lang = data.get("lang", "en")

    if not isinstance(content, str):
        content = str(content)

    filename = f"{type_file}_{lang}.txt"
    return send_file(
        io.BytesIO(content.encode("utf-8-sig")),
        as_attachment=True,
        download_name=filename,
        mimetype="text/plain; charset=utf-8"
    )


# ---------------- DOWNLOAD PDF ----------------
@app.route("/download/pdf", methods=["GET", "POST"])
def download_pdf():
    # Keep existing GET links working; also accept POST for longer transcripts.
    data = request.get_json(silent=True) if request.is_json else None
    data = data or request.form or request.args

    content = data.get("content", "")
    type_file = data.get("type", "transcript")
    lang = data.get("lang", "en")

    if not isinstance(content, str):
        content = str(content)

    try:
        # Search common Windows font locations first.
        font_candidates = [
            r"C:\Windows\Fonts\Nirmala.ttf",
            r"C:\Windows\Fonts\NirmalaUI.ttf",
            r"C:\Windows\Fonts\NirmalaB.ttf",
            r"C:\Windows\Fonts\NotoSansDevanagari-Regular.ttf",
            os.path.join(os.path.dirname(os.path.abspath(__file__)), "fonts", "NotoSansDevanagari-Regular.ttf"),
        ]
        font_path = next((p for p in font_candidates if os.path.isfile(p)), None)

        # Download the free Unicode font once if it is not already available.
        if not font_path:
            fonts_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fonts")
            os.makedirs(fonts_dir, exist_ok=True)
            downloaded_font = os.path.join(fonts_dir, "NotoSansDevanagari-Regular.ttf")
            font_url = (
                "https://raw.githubusercontent.com/openmaptiles/fonts/"
                "master/noto-sans/NotoSansDevanagari-Regular.ttf"
            )

            response = requests.get(
                font_url,
                timeout=(10, 45),
                headers={"User-Agent": "Mozilla/5.0 TranscribeFlow/1.0"}
            )
            response.raise_for_status()

            if len(response.content) < 50000 or not response.content.startswith(b"\x00\x01\x00\x00"):
                raise RuntimeError("The font download did not return a valid TrueType font.")

            with open(downloaded_font, "wb") as font_file:
                font_file.write(response.content)
            font_path = downloaded_font

        pdf = FPDF()
        pdf.set_auto_page_break(auto=True, margin=15)
        pdf.add_page()

        # FPDF2 no longer needs the deprecated uni=True argument.
        pdf.add_font("UnicodeFont", "", font_path)
        pdf.set_font("UnicodeFont", size=12)

        # Use an explicit printable width and reset X for every line.
        # FPDF2 otherwise starts the next multi_cell at the previous
        # cell's right edge, leaving zero width for the following line.
        printable_width = pdf.w - pdf.l_margin - pdf.r_margin
        lines = content.splitlines() or [""]
        for line in lines:
            pdf.set_x(pdf.l_margin)
            pdf.multi_cell(printable_width, 8, line)

        output = pdf.output()
        pdf_bytes = bytes(output) if not isinstance(output, str) else output.encode("latin-1")

        return send_file(
            io.BytesIO(pdf_bytes),
            as_attachment=True,
            download_name=f"{type_file}_{lang}.pdf",
            mimetype="application/pdf"
        )

    except Exception as exc:
        app.logger.exception("PDF download failed")
        return jsonify({
            "error": "PDF creation failed. Details: " + str(exc)
        }), 500


# ---------------- RUN ----------------
if __name__ == "__main__":
    app.run(debug=True, use_reloader=False)
