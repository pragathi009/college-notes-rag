import os
import tempfile

import streamlit as st
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_google_genai import ChatGoogleGenerativeAI


st.set_page_config(
    page_title="College Notes RAG",
    page_icon="🎓",
    layout="wide"
)

st.title("🎓 College Notes RAG Assistant")
st.caption(
    "Upload your college notes and ask questions based only on the uploaded material."
)

load_dotenv()

# Local:
#     .env
#
# Streamlit Cloud:
#     App Settings → Secrets
#
# Secret format:
# GOOGLE_API_KEY = "your_actual_key"
# =========================================================

api_key = os.getenv("GOOGLE_API_KEY")

if not api_key:
    try:
        api_key = st.secrets["GOOGLE_API_KEY"]
    except (KeyError, FileNotFoundError):
        api_key = None


if not api_key:
    st.error(
        "GOOGLE_API_KEY is missing. "
        "Please add GOOGLE_API_KEY to Streamlit Secrets."
    )
    st.stop()

uploaded_file = st.file_uploader(
    "📄 Upload your college notes (PDF)",
    type=["pdf"]
)

if uploaded_file:

    pdf_path = None

    try:

        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=".pdf"
        ) as tmp:

            tmp.write(
                uploaded_file.getbuffer()
            )

            pdf_path = tmp.name

        with st.spinner("📄 Reading your notes..."):

            loader = PyPDFLoader(pdf_path)

            documents = loader.load()

        st.success(
            f"✅ Loaded {len(documents)} pages."
        )
        with st.spinner(
            "✂️ Splitting notes into sections..."
        ):

            splitter = RecursiveCharacterTextSplitter(
                chunk_size=1000,
                chunk_overlap=200
            )

            chunks = splitter.split_documents(
                documents
            )

        st.info(
            f"🧩 Created {len(chunks)} searchable sections."
        )
        with st.spinner(
            "🔎 Building the search index..."
        ):

            embeddings = HuggingFaceEmbeddings(
                model_name=(
                    "sentence-transformers/"
                    "all-MiniLM-L6-v2"
                )
            )

            vectorstore = FAISS.from_documents(
                chunks,
                embeddings
            )

        st.success(
            "✅ Your notes are ready!"
        )
        question = st.text_input(
            "💬 Ask a question:",
            placeholder=(
                "Example: Explain biological vision."
            )
        )


        if question:
            with st.spinner(
                "🔎 Searching your notes..."
            ):

                relevant_docs = (
                    vectorstore.similarity_search(
                        question,
                        k=4
                    )
                )
            context_parts = []

            for doc in relevant_docs:

                page_number = (
                    doc.metadata.get(
                        "page",
                        0
                    ) + 1
                )

                context_parts.append(
                    f"[Page {page_number}]\n"
                    f"{doc.page_content}"
                )

            context = "\n\n".join(
                context_parts
            )

            prompt = f"""
You are a college study assistant.

Answer the student's question ONLY using
the information provided in the uploaded notes.

Rules:

1. Use only the provided notes.
2. Do not use outside knowledge.
3. Do not invent facts.
4. If the answer is not present in the notes,
   say:

"I could not find this information in the uploaded notes."

5. Explain the answer in simple English.
6. Do not return JSON.
7. Do not return Python dictionaries.
8. Do not return API metadata.
9. Return only the answer for the student.
10. Mention page numbers when useful.

UPLOADED NOTES:

{context}

STUDENT QUESTION:

{question}

ANSWER:
"""

            with st.spinner(
                "🤖 Generating answer..."
            ):

                llm = ChatGoogleGenerativeAI(
                    model="gemini-2.5-flash",
                    temperature=0,
                    google_api_key=api_key
                )

                response = llm.invoke(
                    prompt
                )
            answer = ""


            # Try response.text first
            try:

                answer = response.text

            except Exception:

                answer = ""


            # If response.text is empty,
            # inspect response.content
            if not answer:

                content = response.content


                # Normal string
                if isinstance(
                    content,
                    str
                ):

                    answer = content


                # List of content blocks
                elif isinstance(
                    content,
                    list
                ):

                    text_parts = []

                    for item in content:

                        if isinstance(
                            item,
                            str
                        ):

                            text_parts.append(
                                item
                            )

                        elif isinstance(
                            item,
                            dict
                        ):

                            text = item.get(
                                "text",
                                ""
                            )

                            if isinstance(
                                text,
                                str
                            ):

                                text_parts.append(
                                    text
                                )

                    answer = "\n".join(
                        text_parts
                    )


                # Other response format
                else:

                    answer = str(
                        content
                    )


            # Final fallback
            if not answer.strip():

                answer = (
                    "I could not generate an answer."
                )


            st.subheader(
                "💡 Answer"
            )

            st.markdown(
                answer
            )
            st.subheader(
                "📚 Sources from Your Notes"
            )

            for i, doc in enumerate(
                relevant_docs,
                start=1
            ):

                page = (
                    doc.metadata.get(
                        "page",
                        0
                    ) + 1
                )

                with st.expander(
                    f"Source {i} — Page {page}"
                ):

                    st.markdown(
                        doc.page_content
                    )


    except Exception as e:

        st.error(
            "Something went wrong while "
            "processing the PDF or generating the answer."
        )

        st.exception(e)


    finally:

        if pdf_path:

            try:

                os.remove(
                    pdf_path
                )

            except OSError:

                pass