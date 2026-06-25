import os
from io import BytesIO

import streamlit as st
from dotenv import load_dotenv
from reportlab.pdfgen import canvas

from langchain_community.document_loaders import PyPDFLoader

from langchain_text_splitters import (
    RecursiveCharacterTextSplitter
)

from langchain_community.vectorstores import FAISS

from langchain_openai import (
    OpenAIEmbeddings,
    ChatOpenAI
)

from langchain_core.prompts import ChatPromptTemplate


# =====================================================
# CONFIG
# =====================================================

load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

if not OPENAI_API_KEY:
    st.error(
        "OPENAI_API_KEY not found. Please add it to your .env file."
    )
    st.stop()

PDF_FILE = "TNCDBR-2019.pdf"

st.set_page_config(
    page_title="TNCDBR RAG Assistant",
    page_icon="🏗️",
    layout="wide"
)

# =====================================================
# SESSION STATE
# =====================================================

if "vector_db" not in st.session_state:
    st.session_state.vector_db = None

if "pdf_ready" not in st.session_state:
    st.session_state.pdf_ready = False

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "chunks_count" not in st.session_state:
    st.session_state.chunks_count = 0

if "pages_count" not in st.session_state:
    st.session_state.pages_count = 0

if "pdf_loaded" not in st.session_state:
    st.session_state.pdf_loaded = False

# =====================================================
# CUSTOM PROMPT
# =====================================================

custom_prompt_template = """
You are an expert assistant for Tamil Nadu Combined Development and Building Rules (TNCDBR).

Answer ONLY using the supplied context.

Rules:
1. Never use outside knowledge.
2. Never invent information.
3. If the answer is not available in the context, respond:
   "I could not find that information in the uploaded document."
4. Mention rule numbers whenever available.
5. Mention page references whenever available.
6. Use bullet points whenever appropriate.
7. Keep answers professional and concise.

Context:
{context}

Question:
{input}

Answer:
"""


# =====================================================
# PDF EXPORT
# =====================================================

def create_pdf(text):

    buffer = BytesIO()

    pdf = canvas.Canvas(buffer)

    y = 800

    for line in text.split("\n"):

        pdf.drawString(40, y, line[:100])

        y -= 20

        if y < 50:
            pdf.showPage()
            y = 800

    pdf.save()

    buffer.seek(0)

    return buffer


# =====================================================
# BUILD VECTORSTORE
# =====================================================

@st.cache_resource
def build_vectorstore():

    loader = PyPDFLoader(PDF_FILE)

    documents = loader.load()

    if len(documents) == 0:
        raise Exception("PDF contains no pages.")

    full_text = "".join(
        doc.page_content for doc in documents
    )

    if not full_text.strip():
        raise Exception(
            "PDF contains no readable text."
        )

    for doc in documents:
        doc.metadata["page"] = (
            doc.metadata.get("page", 0) + 1
        )

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        separators=[
            "\n\n",
            "\n",
            ".",
            " ",
            ""
        ]
    )

    chunks = splitter.split_documents(
        documents
    )

    embeddings = OpenAIEmbeddings(
        model="text-embedding-3-small"
    )

    vector_db = FAISS.from_documents(
        chunks,
        embeddings
    )

    return (
        vector_db,
        len(documents),
        len(chunks)
    )


# =====================================================
# SIDEBAR
# =====================================================

with st.sidebar:

    st.title("🏗️ TNCDBR Assistant")

    st.markdown("### Statistics")

    st.write(
        f"Pages : {st.session_state.pages_count}"
    )

    st.write(
        f"Chunks : {st.session_state.chunks_count}"
    )

    st.write(
        f"Questions : {len(st.session_state.chat_history)}"
    )

    st.markdown("---")

    st.markdown("### Example Questions")

    st.info("""
• What is Plot Coverage?

• What is FSI?

• What is Setback?

• What is a High Rise Building?

• What is a Competent Authority?

• What are Scrutiny Fees?

• What documents are required for Planning Permission?
""")

    if st.button("🗑 Clear Session"):

        st.session_state.chat_history = []

        st.rerun()

# =====================================================
# HEADER
# =====================================================

st.title(
    "🏗️ Tamil Nadu Building Rules RAG Assistant"
)

st.markdown(
    """
Ask questions directly from the
**Tamil Nadu Combined Development and Building Rules (TNCDBR) 2019**
document.
"""
)

# =====================================================
# PDF LOADING
# =====================================================

if not os.path.exists(PDF_FILE):

    st.error(
        f"{PDF_FILE} not found in project folder."
    )

    st.stop()

if not st.session_state.pdf_loaded:

    try:

        progress = st.progress(0)

        progress.progress(20)

        vector_db, pages, chunks = (
            build_vectorstore()
        )

        progress.progress(100)

        st.session_state.vector_db = vector_db

        st.session_state.pages_count = pages

        st.session_state.chunks_count = chunks

        st.session_state.pdf_ready = True

        st.session_state.pdf_loaded = True

        st.success(
            f"PDF Loaded Successfully | Pages: {pages} | Chunks: {chunks}"
        )

    except Exception as e:

        st.error(str(e))

        st.stop()

# =====================================================
# QUESTION SECTION
# =====================================================

if st.session_state.pdf_ready:

    st.divider()

    st.subheader("Ask a Question")

    question = st.text_input(
        "Enter your question"
    )

    if question:

        with st.spinner("Searching Building Rules..."):

            retriever = (
                st.session_state.vector_db
                .as_retriever(
                    search_kwargs={"k": 5}
                )
            )

            docs = retriever.invoke(question)

            context = "\n\n".join(
                [doc.page_content for doc in docs]
            )

            prompt = ChatPromptTemplate.from_template(
                """
You are an expert assistant for Tamil Nadu Combined Development and Building Rules (TNCDBR).

Answer ONLY from the provided context.

Rules:
- Never use outside knowledge.
- Never invent information.
- If the answer is not available in the context, say:
'I could not find that information in the uploaded document.'

Context:
{context}

Question:
{question}

Answer:
"""
            )

            llm = ChatOpenAI(
                model="gpt-4o-mini",
                temperature=0
            )

            chain = prompt | llm

            response = chain.invoke(
                {
                    "context": context,
                    "question": question
                }
            )

            answer = response.content

            st.markdown("## Answer")

            st.write(answer)

            st.session_state.chat_history.append(
                {
                    "question": question,
                    "answer": answer
                }
            )

            st.markdown("## Source References")

            for i, doc in enumerate(docs):

                page = doc.metadata.get(
                    "page",
                    "Unknown"
                )

                with st.expander(
                    f"Page {page} | Source {i+1}"
                ):

                    st.write(
                        doc.page_content
                    )

            pdf_file = create_pdf(
                f"""
Question:
{question}

Answer:
{answer}
"""
            )

            st.download_button(
                "📥 Download Answer as PDF",
                data=pdf_file,
                file_name="tncdbr_answer.pdf",
                mime="application/pdf"
            )

# =====================================================
# CHAT HISTORY
# =====================================================

if len(st.session_state.chat_history) > 0:

    st.divider()

    st.subheader("Chat History")

    for item in reversed(
        st.session_state.chat_history
    ):

        with st.expander(
            item["question"]
        ):

            st.write(item["answer"])