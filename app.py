
import streamlit as st
import numpy as np
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from groq import Groq

# ---------------------------------
# 1. PAGE CONFIGURATION
# ---------------------------------

st.set_page_config(
    page_title="DocuMind AI",
    page_icon="📚",
    layout="wide"
)

# ---------------------------------
# 2. CUSTOM DESIGN
# ---------------------------------

st.markdown("""
<style>
.stApp {
    background: #0b1020;
    color: white;
}
.main-title {
    font-size: 38px;
    font-weight: bold;
    color: #8bafff;
}
.subtitle {
    color: #b9c5dc;
    font-size: 16px;
}
div.stButton > button {
    background: #536dfe;
    color: white;
    border-radius: 10px;
    border: none;
}
</style>
""", unsafe_allow_html=True)

# ---------------------------------
# 3. LOAD EMBEDDING MODEL
# ---------------------------------

@st.cache_resource
def load_model():
    return SentenceTransformer("all-MiniLM-L6-v2")

# ---------------------------------
# 4. EXTRACT PDF TEXT
# ---------------------------------

def extract_pdf(uploaded_file):
    reader = PdfReader(uploaded_file)
    pages = []

    for page_number, page in enumerate(reader.pages):
        text = page.extract_text() or ""

        if text.strip():
            pages.append({
                "page": page_number + 1,
                "text": text
            })

    return pages

# ---------------------------------
# 5. SPLIT TEXT INTO CHUNKS
# ---------------------------------

def create_chunks(pages, chunk_size=180, overlap=30):
    chunks = []

    for page in pages:
        words = page["text"].split()
        start = 0

        while start < len(words):
            end = start + chunk_size

            chunk_text = " ".join(words[start:end])

            if chunk_text.strip():
                chunks.append({
                    "text": chunk_text,
                    "page": page["page"]
                })

            start += chunk_size - overlap

    return chunks

# ---------------------------------
# 6. CREATE EMBEDDINGS
# ---------------------------------

def create_embeddings(chunks, model):
    texts = [chunk["text"] for chunk in chunks]

    embeddings = model.encode(
        texts,
        normalize_embeddings=True
    )

    return np.array(embeddings)

# ---------------------------------
# 7. RETRIEVE RELEVANT CHUNKS
# ---------------------------------

def retrieve_chunks(question, chunks, embeddings, model, top_k=4):

    question_embedding = model.encode(
        [question],
        normalize_embeddings=True
    )

    scores = np.dot(
        embeddings,
        question_embedding[0]
    )

    best_indices = np.argsort(scores)[::-1][:top_k]

    results = []

    for index in best_indices:
        results.append({
            "text": chunks[index]["text"],
            "page": chunks[index]["page"],
            "score": float(scores[index])
        })

    return results

# ---------------------------------
# 8. GENERATE ANSWER USING GROQ
# ---------------------------------

def generate_answer(question, retrieved):

    api_key = st.secrets["GROQ_API_KEY"]
    client = Groq(api_key=api_key)

    context = "\n\n".join([
        f"Page {item['page']}: {item['text']}"
        for item in retrieved
    ])

    prompt = f"""
You are DocuMind AI, an intelligent document assistant.

Answer the user's question using only the
provided document context.

If the answer is not available in the document,
clearly say that the information was not found.

Explain in simple and clear language.

DOCUMENT CONTEXT:
{context}

USER QUESTION:
{question}
"""

    response = client.chat.completions.create(
        model="openai/gpt-oss-120b",
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ],
        temperature=0.2
    )

    return response.choices[0].message.content

# ---------------------------------
# 9. WEBSITE HEADER
# ---------------------------------

st.markdown(
    '<div class="main-title">📚 DocuMind AI</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'AI-Powered Document Intelligence System Using RAG'
    '</div>',
    unsafe_allow_html=True
)

st.divider()

# ---------------------------------
# 10. SIDEBAR
# ---------------------------------

with st.sidebar:
    st.title("⚙️ Dashboard")

    st.write("Upload your PDF and ask questions.")

    st.info(
        "Supported format: PDF"
    )

    if st.button("Clear Chat"):
        st.session_state.messages = []
        st.rerun()

# ---------------------------------
# 11. PDF UPLOAD
# ---------------------------------

uploaded_file = st.file_uploader(
    "📄 Upload your PDF document",
    type=["pdf"]
)

if uploaded_file:

    file_id = (
        uploaded_file.name,
        uploaded_file.size
    )

    if st.session_state.get("file_id") != file_id:

        with st.spinner("Reading your document..."):

            pages = extract_pdf(uploaded_file)

            chunks = create_chunks(pages)

            if not chunks:
                st.error(
                    "No readable text found in this PDF. "
                    "Scanned PDFs need OCR."
                )
                st.stop()

            model = load_model()

            embeddings = create_embeddings(
                chunks,
                model
            )

            st.session_state.file_id = file_id
            st.session_state.pages = pages
            st.session_state.chunks = chunks
            st.session_state.embeddings = embeddings
            st.session_state.messages = []

        st.success("Document processed successfully!")

    # ---------------------------------
    # 12. DOCUMENT INFORMATION
    # ---------------------------------

    st.subheader("📊 Document Overview")

    col1, col2, col3 = st.columns(3)

    col1.metric("Pages", len(st.session_state.pages))
    col2.metric("Text Chunks", len(st.session_state.chunks))
    col3.metric(
        "Embedding Size",
        st.session_state.embeddings.shape[1]
)

    st.divider()

    # ---------------------------------
    # 13. ASK QUESTIONS
    # ---------------------------------

    st.subheader("💬 Chat with your Document")

    if "messages" not in st.session_state:
        st.session_state.messages = []

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    question = st.chat_input(
        "Ask anything about your PDF..."
    )

    if question:

        st.session_state.messages.append({
            "role": "user",
            "content": question
        })

        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):

            with st.spinner("Searching and generating answer..."):

                try:
                    model = load_model()

                    retrieved = retrieve_chunks(
                        question,
                        st.session_state.chunks,
                        st.session_state.embeddings,
                        model
                    )

                    answer = generate_answer(
                        question,
                        retrieved
                    )

                    st.markdown(answer)

                    st.markdown("**📌 Sources from your PDF**")

                    for item in retrieved:
                        st.caption(
                            f"Page {item['page']} "
                            f"| Relevance: {item['score']:.3f}"
                        )

                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": answer
                    })

                except Exception as error:
                    st.error(
                        f"Something went wrong: {error}"
                    )

    # ---------------------------------
    # 14. DOCUMENT SUMMARY
    # ---------------------------------

    st.divider()

    st.subheader("📝 Document Summary")

    if st.button("Generate Summary"):

        model = load_model()

        sample_question = (
            "Give me a detailed summary of this document."
        )

        retrieved = retrieve_chunks(
            sample_question,
            st.session_state.chunks,
            st.session_state.embeddings,
            model,
            top_k=6
        )

        try:
            summary = generate_answer(
                sample_question,
                retrieved
            )

            st.write(summary)

            st.download_button(
                "Download Summary",
                data=summary,
                file_name="document_summary.txt",
                mime="text/plain"
            )

        except Exception as error:
            st.error(f"Summary error: {error}")

else:

    st.info(
        "👆 Upload a PDF to start using DocuMind AI."
    )

    st.markdown("""
    ### ✨ Features

    - Upload PDF documents
    - AI-powered question answering
    - Semantic document search
    - Automatic document summary
    - Source page references
    """)
