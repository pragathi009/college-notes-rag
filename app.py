import os
import tempfile
import streamlit as st
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

st.set_page_config(page_title="College Notes RAG", page_icon="🎓", layout="wide")
st.title("🎓 College Notes RAG Assistant")
st.caption("Upload your college notes and ask questions based only on the uploaded material.")

api_key = os.getenv("GOOGLE_API_KEY")
if not api_key:
    try:
        api_key = st.secrets["GOOGLE_API_KEY"]
    except KeyError:
        api_key = None

if not api_key:
    st.warning("GOOGLE_API_KEY is missing. Add it in streamlit secrets.")

uploaded_file = st.file_uploader("Upload your college notes (PDF)", type=["pdf"])

if uploaded_file:
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(uploaded_file.getbuffer())
        pdf_path = tmp.name

    try:
        with st.spinner("📄 Reading your notes..."):
            documents = PyPDFLoader(pdf_path).load()

        st.success(f"Loaded {len(documents)} pages.")

        with st.spinner("✂️ Splitting notes into sections..."):
            splitter = RecursiveCharacterTextSplitter(
                chunk_size=1000,
                chunk_overlap=200
            )
            chunks = splitter.split_documents(documents)

        st.info(f"Created {len(chunks)} searchable sections.")

        with st.spinner("🔎 Building the search index..."):
            embeddings = HuggingFaceEmbeddings(
                model_name="sentence-transformers/all-MiniLM-L6-v2"
            )
            vectorstore = FAISS.from_documents(chunks, embeddings)

        st.success("✅ Your notes are ready!")

        question = st.text_input(
            "Ask a question:",
            placeholder="Example: Explain biological vision."
        )

        if question:
            if not api_key:
                st.error("GOOGLE_API_KEY is missing. Add it to .env and restart Streamlit.")
                st.stop()

            with st.spinner("🔎 Searching your notes..."):
                relevant_docs = vectorstore.similarity_search(question, k=4)

            context = "\n\n".join(
                f"[Page {doc.metadata.get('page', 0) + 1}]\n{doc.page_content}"
                for doc in relevant_docs
            )

            prompt = f"""
You are a college study assistant.

Answer the student's question ONLY using the provided notes.

Rules:
1. Use only the information in the provided notes.
2. Do not use outside knowledge.
3. Do not invent facts.
4. If the answer is not present in the notes, say:
"I could not find this information in the uploaded notes."
5. Give the answer in simple English.
6. Do not return JSON, Python dictionaries, metadata, or raw API output.
7. Return only the actual answer for the student.
8. Mention page numbers when useful.

UPLOADED NOTES:
{context}

STUDENT QUESTION:
{question}

ANSWER:
"""

            with st.spinner("🤖 Generating answer..."):
                llm = ChatGoogleGenerativeAI(
                    model="gemini-3.5-flash",
                    temperature=0
                )
                response = llm.invoke(prompt)

            # LangChain may return response.content as a string OR
            # as a list of dictionaries. Extract only generated text.
            answer = ""

            try:
                answer = response.text
            except Exception:
                pass

            if not answer:
                content = response.content

                if isinstance(content, str):
                    answer = content

                elif isinstance(content, list):
                    parts = []

                    for item in content:
                        if isinstance(item, str):
                            parts.append(item)
                        elif isinstance(item, dict):
                            text = item.get("text", "")
                            if isinstance(text, str) and text:
                                parts.append(text)

                    answer = "\n".join(parts)

                else:
                    answer = str(content)

            if not answer.strip():
                answer = "I could not generate an answer."

            st.subheader("💡 Answer")
            st.markdown(answer)

            st.subheader("📚 Sources from Your Notes")

            for i, doc in enumerate(relevant_docs, start=1):
                page = doc.metadata.get("page", 0) + 1

                with st.expander(f"Source {i} — Page {page}"):
                    st.markdown(doc.page_content)

    except Exception as e:
        st.error("Something went wrong while processing the PDF or generating the answer.")
        st.exception(e)

    finally:
        try:
            os.remove(pdf_path)
        except OSError:
            pass
