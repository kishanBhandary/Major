# ==========================================
# 🧠 app.py — AI-Based Dyslexia Assistant (Pegasus Integrated)
# Flask backend integrating OCR, Simplification (Pegasus + Hybrid),
# STT, TTS, Translation, Grammar & Spell Correction
# ==========================================

from flask import after_this_request
import os
import re
import threading
import time
import uuid
import textstat
import requests
import logging
import importlib.resources
import html
from flask import Flask, request, jsonify, render_template, send_file
from symspellpy import SymSpell, Verbosity
from deep_translator import GoogleTranslator, MyMemoryTranslator
from gtts import gTTS

# ==========================================
# 1️⃣ INITIAL SETUP
# ==========================================
print("\n🚀 Initializing Flask AI Backend...")
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("ai_dyslexia_assistant")
app = Flask(__name__)

app.config['UPLOAD_FOLDER'] = os.path.join(os.getcwd(), 'uploads')
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# ==========================================
# 2️⃣ MODEL LOADING (Lightweight at startup; heavy models lazy-loaded)
# ==========================================
print("\n📚 Initializing lightweight components...")

# --- SymSpell (fast, ~30MB) ---
spell_checker = SymSpell(max_dictionary_edit_distance=2, prefix_length=7)
dictionary_path = str(importlib.resources.files("symspellpy") / "frequency_dictionary_en_82_765.txt")
spell_checker.load_dictionary(dictionary_path, term_index=0, count_index=1)
print("✅ SymSpell loaded")

# --- Lazy-loaded heavy models (prevents Render startup timeout / OOM) ---
_model_lock = threading.Lock()
ocr_reader = None
pegasus_tokenizer = None
pegasus_model = None
grammar_tool = None
_grammar_init_attempted = False
stt_model = None


def get_ocr_reader():
    global ocr_reader
    if ocr_reader is None:
        with _model_lock:
            if ocr_reader is None:
                import easyocr
                ocr_reader = easyocr.Reader(['en'])
                print("✅ EasyOCR loaded")
    return ocr_reader


def get_pegasus():
    global pegasus_tokenizer, pegasus_model
    if pegasus_model is None or pegasus_tokenizer is None:
        with _model_lock:
            if pegasus_model is None or pegasus_tokenizer is None:
                import torch
                from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
                device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
                model_name = "tuner007/pegasus_paraphrase"
                pegasus_tokenizer = AutoTokenizer.from_pretrained(model_name)
                pegasus_model = AutoModelForSeq2SeqLM.from_pretrained(model_name).to(device)
                print("✅ Pegasus model loaded")
    return pegasus_tokenizer, pegasus_model


def get_grammar_tool():
    global grammar_tool, _grammar_init_attempted
    if not _grammar_init_attempted:
        with _model_lock:
            if not _grammar_init_attempted:
                _grammar_init_attempted = True
                try:
                    import language_tool_python
                    grammar_tool = language_tool_python.LanguageTool('en-US')
                    print("✅ Grammar tool ready")
                except Exception as e:
                    logger.error(f"Failed to initialize local LanguageTool: {e}")
                    grammar_tool = None
    return grammar_tool


def get_stt_model():
    global stt_model
    if stt_model is None:
        with _model_lock:
            if stt_model is None:
                import whisper
                stt_model = whisper.load_model("base")
                print("✅ Whisper STT ready")
    return stt_model


print("🔹 Using Google Translate + MyMemory fallback for translations")
print("\n✅ Backend ready to serve!\n")

# ==========================================
# 3️⃣ HELPER FUNCTIONS
# ==========================================

def get_online_simple_word(word):
    """Fetch simpler synonyms using Datamuse or WordNet."""
    try:
        url = f"https://api.datamuse.com/words?ml={word}&max=5"
        res = requests.get(url, timeout=3)
        if res.status_code == 200:
            for c in res.json():
                syn = c.get('word', '')
                if syn.isalpha() and len(syn) <= len(word):
                    return syn
    except Exception:
        pass
    try:
        from nltk.corpus import wordnet
        synsets = wordnet.synsets(word)
        if synsets:
            for lemma in synsets[0].lemmas():
                syn = lemma.name().replace("_", " ")
                if len(syn) <= len(word):
                    return syn
    except Exception:
        pass
    return word


def simplify_text_pipeline(text: str) -> str:
    """Pegasus-based deep simplification pipeline."""
    try:
        text = text.strip().replace("\n", " ")
        if not text or len(text.split()) < 4:
            return "This text is already simple or cannot be simplified further."

        readability_score = textstat.flesch_reading_ease(text)
        if readability_score > 85 and len(text.split()) < 10:
            return "This text is already simple or cannot be simplified further."

        tok, mod = get_pegasus()
        prompt = f"Paraphrase this sentence in simple and clear English: {text}"
        inputs = tok([prompt], return_tensors="pt", padding=True, truncation=True).to(mod.device)
        outputs = mod.generate(**inputs, max_length=256, num_beams=5)
        simplified = tok.decode(outputs[0], skip_special_tokens=True).strip()

        replacements = {
            "utilize": "use", "commence": "start", "terminate": "end", "obtain": "get",
            "endeavor": "try", "assist": "help", "numerous": "many", "individuals": "people",
            "subsequent": "next", "therefore": "so", "regarding": "about", "demonstrate": "show",
            "participate": "take part", "consequently": "so", "approximately": "about",
            "attempt": "try", "require": "need", "indicate": "show", "methodology": "method",
            "objective": "goal", "component": "part", "functionality": "use", "obsolete": "outdated",
            "advancement": "progress", "adapt": "adjust", "rapid": "fast", "implementation": "use",
            "policies": "rules", "resources": "materials", "execution": "action", "alleviate": "reduce",
            "impact": "effect", "persistent": "continuous", "convince": "persuade", "indifferent": "uncaring"
        }
        for k, v in replacements.items():
            simplified = re.sub(rf"\b{k}\b", v, simplified, flags=re.IGNORECASE)

        simplified = re.sub(r"\s+", " ", simplified).strip()
        if not simplified or simplified.lower() == text.lower():
            return "This text is already simple or cannot be simplified further."
        return simplified.capitalize()
    except Exception as e:
        logging.error(f"Simplification error: {e}")
        return "Error simplifying text."

def normalize_for_grammar(text):
    """
    Strong normalization before grammar check.
    Fix incorrect uppercase words and simple missing-article patterns.
    """
    if not text or not text.strip():
        return text
    text = text.strip()
    words = text.split()
    # Capitalize first word
    words[0] = words[0].capitalize()
    # Lowercase interior random capitals (except "I")
    for i in range(1, len(words)):
        w = words[i]
        if w and w[0].isupper() and w.lower() != "i":
            words[i] = w.lower()
    norm = " ".join(words)

    # Naive insertion of "the" before some common nouns after certain verbs
    common_nouns = r"bus|car|train|road|school|market|airport|hotel|temple|church|park"
    norm = re.sub(
        rf"\b(take|takes|go|goes|went|ride|rides|reach|reaches|travel|travels) ({common_nouns})\b",
        lambda m: f"{m.group(1)} the {m.group(2)}",
        norm,
        flags=re.IGNORECASE
    )

    if not norm.endswith(('.', '?', '!')):
        norm += "."
    return norm


# ---- Kannada TTS helpers ----
def clean_kannada_text(text: str) -> str:
    """
    Remove characters that commonly break gTTS for Kannada.
    Keeps Kannada block (U+0C80–U+0CFF), ZWJ/ZWNJ, basic punctuation and spaces.
    """
    if not text:
        return text
    # replace line breaks and dashes with spaces/pauses
    txt = text.replace("\r", " ").replace("\n", " ").replace("—", ", ").replace("–", ", ").strip()
    # keep Kannada unicode block, ZWJ/ZWNJ, ASCII letters/numbers, punctuation, and spaces
    txt = re.sub(r"[^\u0C80-\u0CFF\u200C\u200D0-9A-Za-z\s.,?!;:\"'()\u0964\u0965\-]", "", txt)
    # collapse multiple spaces
    txt = re.sub(r"\s{2,}", " ", txt)
    return txt.strip()


def split_into_chunks(text: str, max_chars: int = 1000):
    """
    Split text into chunks by sentence-like boundaries without exceeding max_chars.
    Returns list of chunks.
    """
    if not text:
        return []
    # split on Kannada danda, punctuation, or sentence-end punctuation
    parts = re.split(r'(?<=[\u0964\u0965.!?।])\s+|\n+', text)
    chunks = []
    cur = ""
    for p in parts:
        p = p.strip()
        if not p:
            continue
        if len(cur) + len(p) + 1 <= max_chars:
            cur = (cur + " " + p).strip()
        else:
            if cur:
                chunks.append(cur)
            # if single part is longer than max_chars, split it forcibly
            while len(p) > max_chars:
                chunks.append(p[:max_chars])
                p = p[max_chars:]
            cur = p
    if cur:
        chunks.append(cur)
    return chunks

# ==========================================
# 4️⃣ ROUTES
# ==========================================

@app.route('/')
def index():
    return render_template('index.html')

# --- OCR ---
@app.route('/api/ocr', methods=['POST'])
def ocr_endpoint():
    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'}), 400
    file = request.files['file']
    if not file.filename:
        return jsonify({'error': 'Empty file name'}), 400

    fname = f"{int(time.time())}_{file.filename}"
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], fname)
    try:
        file.save(filepath)
        result = get_ocr_reader().readtext(filepath, detail=0, paragraph=True)
        if not result:
            return jsonify({'error': 'No text found in image'}), 400
        return jsonify({'text': " ".join(result)})
    except Exception as e:
        logging.error(f"OCR error: {e}")
        return jsonify({'error': 'Failed to process image'}), 500
    finally:
        if os.path.exists(filepath):
            try:
                os.remove(filepath)
            except Exception:
                pass

# --- Pegasus Simplification ---
@app.route('/api/simplify', methods=['POST'])
def simplify_endpoint():
    data = request.get_json(silent=True) or {}
    text = data.get('text', '')
    if not text:
        return jsonify({'error': 'No text provided'}), 400
    simplified = simplify_text_pipeline(text)
    return jsonify({'simplified_text': simplified})

# --- Hybrid Simplification (Pegasus + Lexical + Grammar) ---
@app.route("/api/simplify_hybrid", methods=["POST"])
def simplify_hybrid():
    """Hybrid simplification with Pegasus, Lexical, and Grammar correction."""
    try:
        data = request.get_json(silent=True) or {}
        text = data.get("text", "").strip()
        if not text or len(text.split()) < 4:
            return jsonify({"simplified_text": "This text is already simple or cannot be simplified further."})

        words = text.split()
        readability_score = textstat.flesch_reading_ease(text)
        has_complex = any(len(w) > 8 or textstat.syllable_count(w) > 3 for w in words)
        if readability_score > 85 and len(words) < 10 and not has_complex:
            return jsonify({"simplified_text": "This text is already simple or cannot be simplified further."})

        # Step 1: Pegasus Simplification (with lexical fallback if low memory)
        try:
            tok, mod = get_pegasus()
            prompt = f"Rewrite this in simple and clear English: {text}"
            inputs = tok([prompt], return_tensors="pt", truncation=True, padding="longest").to(mod.device)
            outputs = mod.generate(**inputs, max_length=256, num_beams=5, temperature=1.0)
            simplified_text = tok.decode(outputs[0], skip_special_tokens=True).strip()
        except Exception as peg_err:
            logger.warning(f"Pegasus unavailable, using lexical simplification fallback: {peg_err}")
            simplified_text = text

        # Step 2: Replace complex words
        for word in simplified_text.split():
            if len(word) > 8 or textstat.syllable_count(word) > 3:
                simpler = get_online_simple_word(word)
                simplified_text = simplified_text.replace(word, simpler)

        # Step 3: Grammar correction (normalize first)
        gt = get_grammar_tool()
        if gt:
            try:
                from language_tool_python import utils as lt_utils
                normalized = normalize_for_grammar(simplified_text)
                matches = gt.check(normalized)
                corrected_text = lt_utils.correct(normalized, matches)
            except Exception as ge:
                logger.error(f"Grammar fallback in hybrid simplification failed: {ge}")
                corrected_text = simplified_text
        else:
            corrected_text = simplified_text

        # Step 4: Split very long sentences
        sentences = re.split(r'(?<=[.!?])\s+', corrected_text)
        final_text = []
        for s in sentences:
            s = s.strip()
            if len(s.split()) > 25:
                mid = len(s.split()) // 2
                s = " ".join(s.split()[:mid]) + ". " + " ".join(s.split()[mid:])
            final_text.append(s)
        final_text = " ".join(final_text).strip()

        return jsonify({"simplified_text": final_text})

    except Exception as e:
        logging.error(f"Hybrid simplification error: {e}")
        return jsonify({"simplified_text": "Error simplifying text."})

# --- Grammar Correction ---
@app.route('/api/grammar', methods=['POST'])
def grammar_endpoint():
    data = request.get_json(silent=True) or {}
    text = data.get('text', '')
    if not text:
        return jsonify({'error': 'No text provided'}), 400

    # Normalize for better detection (capitalization & simple patterns)
    normalized = normalize_for_grammar(text)
    gt = get_grammar_tool()

    if not gt:
        # If local LanguageTool not available (e.g. low RAM), try LanguageTool public API
        try:
            api_res = requests.post(
                "https://api.languagetool.org/v2/check",
                data={"text": normalized, "language": "en-US"},
                timeout=8,
            )
            api_res.raise_for_status()
            api_matches = api_res.json().get("matches", [])
            corrected_chars = list(normalized)
            for m in sorted(api_matches, key=lambda x: x.get("offset", 0), reverse=True):
                reps = m.get("replacements") or []
                if reps:
                    s = m["offset"]
                    e = s + m["length"]
                    corrected_chars[s:e] = list(reps[0]["value"])
            return jsonify({
                'highlighted_text': html.escape(normalized),
                'corrected_text': "".join(corrected_chars),
                'match_count': len(api_matches)
            })
        except Exception:
            return jsonify({
                'highlighted_text': html.escape(normalized),
                'corrected_text': normalized,
                'match_count': 1 if normalized.strip().lower() != text.strip().lower() else 0
            })

    try:
        from language_tool_python import utils as lt_utils
        matches = gt.check(normalized)
        corrected = lt_utils.correct(normalized, matches)

        # Build highlighted HTML safely (escape non-error parts)
        highlighted_parts = []
        last_idx = 0
        for m in sorted(matches, key=lambda x: x.offset):
            start = max(0, m.offset)
            end = start + (m.errorLength if getattr(m, 'errorLength', 0) and m.errorLength > 0 else 1)
            # ensure indices are safe
            start = min(start, len(normalized))
            end = min(end, len(normalized))

            # add safe escaped chunk before the error
            if last_idx < start:
                highlighted_parts.append(html.escape(normalized[last_idx:start]))

            # error slice
            error_slice = html.escape(normalized[start:end])
            suggestion = m.replacements[0] if m.replacements else ""
            title_text = html.escape(suggestion) if suggestion else html.escape(m.message or "Suggestion")
            highlighted_parts.append(f'<span class="grammar-error" title="{title_text}" data-suggestion="{html.escape(suggestion)}">{error_slice}</span>')
            last_idx = end

        if last_idx < len(normalized):
            highlighted_parts.append(html.escape(normalized[last_idx:]))

        highlighted_html = "".join(highlighted_parts)

        return jsonify({
            'highlighted_text': highlighted_html,
            'corrected_text': corrected,
            'match_count': len(matches)
        })
    except Exception as e:
        logging.error(f"Grammar error: {e}")
        return jsonify({
            'highlighted_text': html.escape(normalized),
            'corrected_text': normalized,
            'match_count': 0
        })

# --- Spellcheck ---
@app.route('/api/spellcheck', methods=['POST'])
def spellcheck_endpoint():
    data = request.get_json()
    text = data.get('text', '').strip()
    if not text:
        return jsonify({'error': 'No text provided'}), 400
    words = re.findall(r"[\w']+|[.,!?;]", text)
    highlighted_words, corrected_words = [], []
    match_count = 0
    for word in words:
        if not word.isalpha():
            highlighted_words.append(html.escape(word))
            corrected_words.append(word)
            continue
        suggestions = spell_checker.lookup(word.lower(), Verbosity.CLOSEST, max_edit_distance=2)
        if suggestions and suggestions[0].term.lower() != word.lower():
            suggestion = suggestions[0].term
            highlighted_words.append(f'<span class="misspelled" title="Did you mean: {html.escape(suggestion)}?">{html.escape(word)}</span>')
            corrected_words.append(suggestion)
            match_count += 1
        else:
            highlighted_words.append(html.escape(word))
            corrected_words.append(word)
    return jsonify({
        'highlighted_text': " ".join(highlighted_words),
        'corrected_text': " ".join(corrected_words),
        'match_count': match_count
    })

# --- STT ---
@app.route('/api/stt', methods=['POST'])
def stt_endpoint():
    if 'audio_data' not in request.files:
        return jsonify({'error': 'No audio file'}), 400
    audio = request.files['audio_data']
    tmp_name = f"stt_{int(time.time())}.wav"
    path = os.path.join(app.config['UPLOAD_FOLDER'], tmp_name)
    try:
        audio.save(path)
        result = get_stt_model().transcribe(path)
        return jsonify({'text': result.get('text', '')})
    except Exception as e:
        logging.error(f"STT error: {e}")
        return jsonify({'error': 'Failed to transcribe audio'}), 500
    finally:
        if os.path.exists(path):
            try:
                os.remove(path)
            except Exception:
                pass

# --- TTS ---
@app.route('/api/tts', methods=['POST'])
def tts_endpoint():
    data = request.get_json(silent=True) or {}
    text = data.get('text', '')
    lang = data.get('lang', 'en')

    if not text:
        return jsonify({'error': 'No text provided'}), 400

    if lang != 'kn':
        return jsonify({'error': 'English TTS handled by browser'}), 400

    # Clean Kannada text
    kn_text = clean_kannada_text(text)
    if not kn_text:
        return jsonify({'error': 'Translated text empty or contains unsupported characters for Kannada TTS.'}), 400

    out_name = f"tts_{int(time.time())}_{uuid.uuid4().hex[:8]}.mp3"
    out = os.path.join(app.config['UPLOAD_FOLDER'], out_name)

    # Ensure we delete after response using after_this_request + delayed thread (Windows safe)
    @after_this_request
    def schedule_deletion(response):
        def delayed_delete(fp):
            time.sleep(1.0)  # short delay to allow Flask to finish streaming on Windows
            try:
                if os.path.exists(fp):
                    os.remove(fp)
            except Exception as e:
                logger.warning(f"Failed to delete temp tts file {fp}: {e}")

        threading.Thread(target=delayed_delete, args=(out,), daemon=True).start()
        return response

    # attempt single-shot gTTS
    try:
        tts = gTTS(text=kn_text, lang='kn')
        tts.save(out)
        return send_file(out, as_attachment=False, mimetype='audio/mpeg')
    except Exception as e_single:
        logger.warning(f"gTTS single-shot failed: {e_single}. Attempting chunked generation.")

    # chunked fallback
    chunks = split_into_chunks(kn_text, max_chars=1000)
    if not chunks:
        return jsonify({'error': 'Failed to prepare Kannada TTS chunks.'}), 500

    temp_files = []
    try:
        for i, chunk in enumerate(chunks):
            tmp_name = f"{out_name}.part{i}.mp3"
            tmp_path = os.path.join(app.config['UPLOAD_FOLDER'], tmp_name)
            try:
                gTTS(text=chunk, lang='kn').save(tmp_path)
                temp_files.append(tmp_path)
            except Exception as ge:
                logger.error(f"Failed to generate chunk {i}: {ge}")
                # cleanup partials
                for tf in temp_files:
                    try:
                        os.remove(tf)
                    except Exception:
                        pass
                return jsonify({'error': f'Failed to generate Kannada audio chunk {i}.'}), 500

        # attempt to concatenate using pydub if installed, otherwise raw MP3 byte concat
        try:
            from pydub import AudioSegment
            combined = AudioSegment.from_file(temp_files[0], format="mp3")
            for tf in temp_files[1:]:
                combined += AudioSegment.from_file(tf, format="mp3")
            combined.export(out, format="mp3")
        except Exception as pydub_err:
            logger.warning(f"pydub concat unavailable ({pydub_err}); falling back to binary MP3 concatenation.")
            with open(out, "wb") as outfile:
                for tf in temp_files:
                    with open(tf, "rb") as infile:
                        outfile.write(infile.read())

        for tf in temp_files:
            try:
                os.remove(tf)
            except Exception:
                pass
        return send_file(out, as_attachment=False, mimetype='audio/mpeg')

    except Exception as gen_err:
        logger.error(f"Chunked TTS generation failed: {gen_err}")
        for tf in temp_files:
            try:
                os.remove(tf)
            except Exception:
                pass
        return jsonify({'error': 'Failed to generate Kannada audio.'}), 500

def translate_to_kannada(text: str) -> str:
    """Translate text to Kannada using GTX endpoint with deep-translator fallbacks."""
    chunks = split_into_chunks(text, max_chars=4500) or [text]

    # 1. Primary: Google Translate GTX endpoint (avoids /m scraping rate limits)
    try:
        translated_parts = []
        for chunk in chunks:
            res = requests.get(
                "https://translate.googleapis.com/translate_a/single",
                params={"client": "gtx", "sl": "auto", "tl": "kn", "dt": "t", "q": chunk},
                timeout=10,
            )
            res.raise_for_status()
            payload = res.json()
            part = "".join(seg[0] for seg in payload[0] if seg and seg[0])
            if not part:
                raise ValueError("Empty GTX translation")
            translated_parts.append(part)
        return " ".join(translated_parts).strip()
    except Exception as gtx_err:
        logger.warning(f"GTX translation failed, trying GoogleTranslator: {gtx_err}")

    # 2. Fallback: deep-translator GoogleTranslator
    try:
        translated_parts = [
            GoogleTranslator(source='auto', target='kn').translate(chunk)
            for chunk in chunks
        ]
        result = " ".join(p for p in translated_parts if p).strip()
        if result:
            return result
    except Exception as gt_err:
        logger.warning(f"GoogleTranslator failed, trying MyMemoryTranslator: {gt_err}")

    # 3. Fallback: MyMemoryTranslator (free, no key)
    mm_chunks = split_into_chunks(text, max_chars=450) or [text]
    translated_parts = [
        MyMemoryTranslator(source='en-GB', target='kn-IN').translate(chunk)
        for chunk in mm_chunks
    ]
    result = " ".join(p for p in translated_parts if p).strip()
    if not result:
        raise RuntimeError("All translation providers returned empty output.")
    return result


# --- Translation ---
@app.route('/api/translate', methods=['POST'])
def translate_endpoint():
    data = request.get_json(silent=True) or {}
    text = data.get('text', '').strip()
    if not text:
        return jsonify({'error': 'No text provided'}), 400
    try:
        translated = translate_to_kannada(text)
        return jsonify({'translated_text': translated})
    except Exception as e:
        logging.error(f"Translation error: {e}")
        return jsonify({'error': f'Failed to translate text: {e}'}), 500

# ==========================================
# 5️⃣ RUN THE APP
# ==========================================
if __name__ == '__main__':
    print("🌐 Starting Flask server on http://127.0.0.1:8080")
    app.run(debug=True, port=8080)
