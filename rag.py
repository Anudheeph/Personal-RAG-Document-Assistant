import os
from langchain_groq import ChatGroq
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_core.messages import HumanMessage, AIMessage


def load_documents():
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
    return documents


def split_documents(documents):
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    return splitter.split_documents(documents)


def create_vectorstore(chunks):
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    return Chroma.from_documents(chunks, embeddings, persist_directory="./chroma_db")


def ask(question, chat_history, retriever, llm):
    docs = retriever.invoke(question)
    context = "\n\n".join([d.page_content for d in docs])
    history_text = ""
    for msg in chat_history[-10:]:
        if isinstance(msg, HumanMessage):
            history_text += f"Human: {msg.content}\n"
        else:
            history_text += f"Assistant: {msg.content}\n"
    prompt = f"You are a helpful assistant. Answer the question ONLY using the context below. If the answer is not in the context, say 'I could not find that in your documents.'\n\nContext:\n{context}\n\nConversation so far:\n{history_text}\nHuman: {question}\nAssistant:"
    response = llm.invoke(prompt)
    return response.content


def main():
    print("Loading documents...")
    documents = load_documents()
    if not documents:
        print("No documents found. Add files to docs/ and try again.")
        return
    print(f"Loaded {len(documents)} document pages")
    chunks = split_documents(documents)
    print(f"Split into {len(chunks)} chunks")
    vectorstore = create_vectorstore(chunks)
    print("Vector store ready")
    llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0.3)
    retriever = vectorstore.as_retriever(search_kwargs={"k": 4})
    chat_history = []
    print("\nRAG Assistant ready. Type your questions (quit to exit):\n")
    while True:
        question = input("You: ")
        if question.lower() in ["quit", "exit", "q"]:
            break
        answer = ask(question, chat_history, retriever, llm)
        chat_history.append(HumanMessage(content=question))
        chat_history.append(AIMessage(content=answer))
        print(f"\nAssistant: {answer}\n")


if __name__ == "__main__":
    main()