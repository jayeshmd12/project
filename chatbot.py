from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
import fitz  # PyMuPDF
from docx import Document
import re
import os
from langdetect import detect
from googletrans import Translator
from deep_translator import GoogleTranslator

# =========================================================
# LOAD MULTILINGUAL MODEL
# =========================================================

# Supports:
# Tamil, Hindi, Malayalam, Kannada, Telugu, English
model = SentenceTransformer(
    'paraphrase-multilingual-MiniLM-L12-v2'
)

translator = Translator(
    service_urls=[
        'translate.googleapis.com'
    ]
)

# =========================================================
# EXTRACT TEXT FROM FILES
# =========================================================

def extract_text(file_path):

    text = ""

    # ---------------- PDF ----------------
    if file_path.lower().endswith(".pdf"):

        try:
            doc = fitz.open(file_path)

            for page in doc:
                page_text = page.get_text()

                if page_text:
                    text += page_text + "\n"

        except Exception as e:
            text = f"Error reading PDF: {str(e)}"

    # ---------------- DOCX ----------------
    elif file_path.lower().endswith(".docx"):

        try:
            doc = Document(file_path)

            paragraphs = []

            for para in doc.paragraphs:

                if para.text.strip():
                    paragraphs.append(para.text)

            text = "\n".join(paragraphs)

        except Exception as e:
            text = f"Error reading DOCX: {str(e)}"

    # ---------------- TXT ----------------
    elif file_path.lower().endswith(".txt"):

        try:
            with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                text = f.read()

        except Exception as e:
            text = f"Error reading TXT: {str(e)}"

    else:
        text = "Unsupported file format."

    return text


# =========================================================
# CLEAN TEXT
# =========================================================

def clean_text(text):

    text = re.sub(r'\s+', ' ', text)

    return text.strip()


# =========================================================
# SPLIT TEXT INTO CHUNKS
# =========================================================

def split_text(text, chunk_size=700):

    text = clean_text(text)

    # multilingual sentence split
    sentences = re.split(r'(?<=[.!?।])\s+', text)

    chunks = []

    current_chunk = ""

    for sentence in sentences:

        sentence = sentence.strip()

        if not sentence:
            continue

        if len(current_chunk) + len(sentence) < chunk_size:

            current_chunk += sentence + " "

        else:

            chunks.append(current_chunk.strip())

            current_chunk = sentence + " "

    if current_chunk:
        chunks.append(current_chunk.strip())

    return chunks


# =========================================================
# CREATE VECTOR DATABASE
# =========================================================

def create_index(chunks):

    embeddings = model.encode(
        chunks,
        convert_to_numpy=True
    )

    embeddings = np.array(embeddings).astype("float32")

    dimension = embeddings.shape[1]

    index = faiss.IndexFlatL2(dimension)

    index.add(embeddings)

    return index


# =========================================================
# DETECT LANGUAGE
# =========================================================

def detect_language(text):

    try:
        return detect(text)
    except:
        return "en"


# =========================================================
# TRANSLATE TEXT
# =========================================================

def translate_text(text, target_lang):

    try:

        # ============================================
        # LANGUAGE MAP
        # ============================================

        lang_map = {
            "en": "english",
            "ta": "tamil",
            "hi": "hindi",
            "ml": "malayalam",
            "kn": "kannada",
            "te": "telugu"
        }

        target_language = lang_map.get(
            target_lang,
            "english"
        )

        # ============================================
        # TRANSLATE
        # ============================================

        translated = GoogleTranslator(
            source='auto',
            target=target_language
        ).translate(text)

        return translated

    except Exception as e:

        print("Translation Error:", e)

        return text

# =========================================================
# ANSWER QUESTION
# =========================================================
def answer_question(
    question,
    chunks,
    index,
    target_lang="en"
):

    if not chunks:
        return "No document content found."

    try:

        # ============================================
        # QUESTION EMBEDDING
        # ============================================

        q_embedding = model.encode(
            [question],
            convert_to_numpy=True
        )

        q_embedding = np.array(
            q_embedding
        ).astype("float32")

        # ============================================
        # SEARCH
        # ============================================

        distances, indices = index.search(
            q_embedding,
            k=3
        )

        matched_chunks = []

        for idx in indices[0]:

            if idx < len(chunks):

                matched_chunks.append(
                    chunks[idx]
                )

        if not matched_chunks:
            return "Answer not found."

        # ============================================
        # FINAL ANSWER
        # ============================================

        final_answer = " ".join(
            matched_chunks
        )

        # ============================================
        # TRANSLATE TO SELECTED LANGUAGE
        # ============================================

        final_answer = translate_text(
            final_answer,
            target_lang
        )

        return final_answer

    except Exception as e:

        return f"Error: {str(e)}"
# =========================================================
# OPTIONAL TEST
# =========================================================

if __name__ == "__main__":

    sample_file = "sample.txt"

    if os.path.exists(sample_file):

        text = extract_text(sample_file)

        chunks = split_text(text)

        index = create_index(chunks)

        while True:

            q = input("\nAsk Question: ")

            if q.lower() == "exit":
                break

            ans = answer_question(q, chunks, index)

            print("\nAnswer:\n")
            print(ans)
