import streamlit as st
import sqlite3
import os
import pandas as pd
import fitz
from datetime import datetime
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_groq import ChatGroq
from google.colab import userdata

st.set_page_config(page_title="Enterprise AI Assistant", layout="wide")
st.title("Enterprise AI Knowledge Assistant")
st.write("Chatbot internal perusahaan berbasis Llama3 + LangChain")

# Initialize Session State for Chat
if "messages" not in st.session_state:
    st.session_state.messages = []

# Sidebar Configurations
st.sidebar.header("Pengaturan & Status")
try:
    GROQ_API_KEY = userdata.get('GROQ_API_KEY')
except Exception:
    GROQ_API_KEY = st.sidebar.text_input("Input Groq API Key manual:", type="password")

temp_val = st.sidebar.slider("AI Temperature (Kreativitas)", 0.0, 1.0, 0.5, 0.1)

# Thread-safe Database Initialization
@st.cache_resource
def get_db_connection():
    conn = sqlite3.connect("company.db", check_same_thread=False)
    conn.execute("CREATE TABLE IF NOT EXISTS chat_history (id INTEGER PRIMARY KEY AUTOINCREMENT, question TEXT, answer TEXT, created_at DATE DEFAULT (DATE('now')))")
    return conn

conn = get_db_connection()

# Knowledge Base Loading
@st.cache_resource
def setup_knowledge_base():
    pdfs = ["SOP_HR_Perusahaan.pdf", "SOP_IT_Security.pdf", "SOP_Reimbursement.pdf"]
    docs = []
    loaded_files = []
    for pdf in pdfs:
        if os.path.exists(pdf):
            try:
                doc = fitz.open(pdf)
                text = "".join([page.get_text() for page in doc])
                splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=100)
                chunks = splitter.split_text(text)
                docs.extend([Document(page_content=c, metadata={"source": pdf}) for c in chunks])
                loaded_files.append(pdf)
            except Exception as e:
                st.sidebar.error(f"Error reading {pdf}: {e}")

    if not docs:
        return None, []

    try:
        embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
        vs = FAISS.from_documents(docs, embeddings)
        return vs, loaded_files
    except Exception as e:
        st.sidebar.error(f"Embedding Error: {e}")
        return None, []

vectorstore, active_docs = setup_knowledge_base()

if vectorstore:
    st.sidebar.success("✅ Knowledge Base Ready")
    with st.sidebar.expander("Daftar Dokumen Aktif"):
        for doc_name in active_docs:
            st.write(f"- 📄 {doc_name}")
else:
    st.sidebar.error("❌ Knowledge Base Empty")

# Analytics & Controls Dashboard
st.divider()
with st.expander("📊 Dashboard Analitik & Kontrol", expanded=False):
    col1, col2, col3, col4 = st.columns(4)

    # Get Data for analytics
    df_history = pd.read_sql_query("SELECT * FROM chat_history", conn)
    today_str = datetime.now().strftime('%Y-%m-%d')
    total_today = len(df_history[df_history['created_at'] == today_str])

    col1.metric("Total Chat Hari Ini", total_today)
    col2.metric("Dokumen Terdaftar", len(active_docs))

    # Feature: Refresh Chat Balloons (UI only)
    if col3.button("🔄 Refresh Chat UI"):
        st.rerun()

    # Feature: Show/Hide Database
    show_db = col4.toggle("📂 Lihat Database", value=False)

    if show_db:
        st.write("### Data Chat dari Database")
        st.dataframe(df_history, use_container_width=True)

    # Category stats
    if not df_history.empty:
        hr_q = df_history['question'].str.contains('HR|karyawan|cuti', case=False).sum()
        it_q = df_history['question'].str.contains('IT|keamanan|password|akses', case=False).sum()
        reim_q = df_history['question'].str.contains('reimbursement|biaya|klaim', case=False).sum()

        stats_data = pd.DataFrame({
            'Kategori': ['HR', 'IT Security', 'Reimbursement'],
            'Jumlah Pertanyaan': [hr_q, it_q, reim_q]
        })
        st.bar_chart(stats_data.set_index('Kategori'))

# Display Chat History from Session State
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Chat Logic
query = st.chat_input("Ketik pesanmu di sini...")

if query:
    if not GROQ_API_KEY:
        st.error("GROQ_API_KEY tidak ditemukan!")
    elif not vectorstore:
        st.error("Dokumen PDF tidak ditemukan.")
    else:
        st.session_state.messages.append({"role": "user", "content": query})
        with st.chat_message("user"): st.markdown(query)

        try:
            with st.spinner("Menganalisis dokumen..."):
                llm = ChatGroq(model="llama-3.3-70b-versatile", groq_api_key=GROQ_API_KEY, temperature=temp_val)
                context_docs = vectorstore.similarity_search(query, k=3)
                context_text = "\n".join([d.page_content for d in context_docs])

                prompt = f"Konteks Dokumen:\n{context_text}\n\nPertanyaan: {query}"
                answer = llm.invoke(prompt).content

                st.session_state.messages.append({"role": "assistant", "content": answer})
                with st.chat_message("assistant"): st.markdown(answer)

                # Save to DB for Analytics
                with conn:
                    conn.execute("INSERT INTO chat_history (question, answer) VALUES (?, ?)", (query, answer))
        except Exception as e:
            st.error(f"Application Error: {str(e)}")

# Sidebar Management
if st.sidebar.checkbox("Maintenance Database"):
    st.subheader("Danger Zone")
    if st.button("❌ Hapus Permanen Seluruh Riwayat"):
        with conn: conn.execute("DELETE FROM chat_history")
        st.session_state.messages = []
        st.rerun()
