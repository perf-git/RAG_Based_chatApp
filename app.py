import streamlit as st
import os
from dotenv import load_dotenv

from langchain_community.document_loaders import UnstructuredURLLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

# --------------------------------------------------
# ENV SETUP
# --------------------------------------------------
load_dotenv()

# --------------------------------------------------
# PAGE CONFIG (must be first Streamlit command)
# --------------------------------------------------
st.set_page_config(
    page_title="RAG AI Assistant",
    page_icon="🤖",
    layout="wide"
)

# --------------------------------------------------
# HEADER
# --------------------------------------------------
st.markdown(
    """
    <h1 style="text-align:center;">🤖 RAG AI Assistant</h1>
    <p style="text-align:center; color: gray;">
        Ask questions from GeeksforGeeks articles using Groq + Chroma
    </p>
    """,
    unsafe_allow_html=True
)

# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------
with st.sidebar:
    st.header("📌 About")
    st.write(
        """
        This app uses **Retrieval-Augmented Generation (RAG)**  
        powered by:
        - 🧠 Groq LLM  
        - 📦 Chroma Vector DB  
        - 🔎 HuggingFace Embeddings  
        """
    )

    st.divider()
    st.write("🔐 Groq API Key Status:")
    if os.getenv("GROQ_API_KEY"):
        st.success("Loaded")
    else:
        st.error("Not Found")

    st.divider()
    st.caption("Built with ❤️ using Streamlit")

# --------------------------------------------------
# LOAD RAG PIPELINE (cached)
# --------------------------------------------------
@st.cache_resource
def setup_rag():
    urls = [
        "https://www.geeksforgeeks.org/machine-learning/machine-learning/",
        "https://www.geeksforgeeks.org/artificial-intelligence/what-is-artificial-intelligence-ai/"
    ]

    loader = UnstructuredURLLoader(urls=urls)
    data = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )
    docs = splitter.split_documents(data)

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    vectorstore = Chroma.from_documents(
        documents=docs,
        embedding=embeddings,
        persist_directory="./chroma_db"
    )

    retriever = vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 3}
    )

    llm = ChatGroq(
        model="llama-3.1-8b-instant",
        groq_api_key=os.environ["GROQ_API_KEY"]
    )

    prompt = PromptTemplate.from_template(
        """
        Answer the question using ONLY the context below.
        If the answer is not in the context, say you don't know.

        Context:
        {context}

        Question:
        {question}
        """
    )

    rag_chain = (
        {
            "context": retriever,
            "question": RunnablePassthrough()
        }
        | prompt
        | llm
        | StrOutputParser()
    )

    return rag_chain


rag_chain = setup_rag()

# --------------------------------------------------
# CHAT STATE
# --------------------------------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []

# --------------------------------------------------
# CHAT UI
# --------------------------------------------------
st.subheader("💬 Ask your question")

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])

user_query = st.chat_input("Type your question here...")

if user_query:
    # Show user message
    st.session_state.messages.append(
        {"role": "user", "content": user_query}
    )
    with st.chat_message("user"):
        st.write(user_query)

    # Generate response
    with st.chat_message("assistant"):
        with st.spinner("Thinking... 🤔"):
            answer = rag_chain.invoke(user_query)
            st.write(answer)

    st.session_state.messages.append(
        {"role": "assistant", "content": answer}
    )
