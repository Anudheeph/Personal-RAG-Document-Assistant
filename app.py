import os
import streamlit as st
from langchain_groq import ChatGroq
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_core.messages import HumanMessage, AIMessage

st.set_page_config(page_title="RAG Assistant", page_icon="📄")
st.title("RAG Document Assistant")
st.caption("Ask questions from your documents")

@st.cache_resource
def load_rag():
    docs_path = "./docs"
    loaders = []
    for file in os.listdir(docs_path):
        if file.endswith(".pdf"):
            loaders.append(PyPDFLoader(os.path.join(docs_path, file)))
        elif file.endswith(".txt") or file.endswith(".md"):
            loaders.append(TextLoader(os.path.join(docs_path, file)))
    documents = []
    for loader in loaders:
        documents.extend(loader.load())
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = splitter.split_documents(documents)
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    vectorstore = Chroma.from_documents(chunks, embeddings, persist_directory="./chroma_db")
    retriever = vectorstore.as_retriever(search_kwargs={"k": 4})
    llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0.3)
    return retriever, llm, [f.name for f in __import__('pathlib').Path(docs_path).iterdir()]

retriever, llm, doc_names = load_rag()

with st.sidebar:
    st.header("Your Documents")
    for name in doc_names:
        st.markdown(f"📄 {name}")

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])
        if "source" in msg:
            st.caption(f"Source: {msg['source']}")

if question := st.chat_input("Ask a question about your documents..."):
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.write(question)

    docs = retriever.invoke(question)
    context = "\n\n".join([d.page_content for d in docs])
    sources = list(set([d.metadata.get("source", "unknown") for d in docs]))
    source_text = ", ".join([s.split("\\")[-1] for s in sources])

    history_text = ""
    for m in st.session_state.messages[-10:]:
        role = "Human" if m["role"] == "user" else "Assistant"
        history_text += f"{role}: {m['content']}\n"

    prompt = f"You are a helpful assistant. Answer ONLY from the context below. If not found, say 'I could not find that in your documents.'\n\nContext:\n{context}\n\nConversation:\n{history_text}\nAssistant:"

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            response = llm.invoke(prompt)
            answer = response.content
            st.write(answer)
            st.caption(f"Source: {source_text}")

    st.session_state.messages.append({
        "role": "assistant",
        "content": answer,
        "source": source_text
    })