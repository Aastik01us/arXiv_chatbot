import streamlit as st
import pandas as pd
import json
import os
import google.generativeai as genai
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document


st.title("🧠 ArXiv Expert Chatbot (Google Gemini)")
st.markdown(
    "Ask research questions and get AI-generated explanations from arXiv papers."
)

google_api_key = st.text_input(
    "🔑 Enter your Google AI API Key", type="password")

if google_api_key:
    genai.configure(api_key=google_api_key)

    @st.cache_data
    def load_data():
        json_path = (
            "C:\\Users\\ASUS\\Downloads\\null class\\task4_arxiv_chatbot\\arxiv-metadata-oai-snapshot.json"
        )

        if not os.path.exists(json_path):
            st.error(f"❌ File not found: {json_path}")
            return pd.DataFrame()

        max_records = 1000  # adjust upward if you have more RAM
        records = []

        with open(json_path, "r", encoding="utf-8") as f:
            for i, line in enumerate(f):
                if i >= max_records:
                    break
                try:
                    record = json.loads(line)
                    records.append(record)
                except json.JSONDecodeError:
                    continue

        if not records:
            st.error("❌ No valid records found in JSON file.")
            return pd.DataFrame()

        df = pd.DataFrame(records)
        required_cols = ["title", "abstract", "categories"]

        if not all(col in df.columns for col in required_cols):
            st.error(
                "❌ The JSON file must contain 'title', 'abstract', and 'categories' fields."
            )
            return pd.DataFrame()

        df = df[required_cols].dropna()
        df["content"] = df["title"] + " - " + df["abstract"]
        return df

    df = load_data()

    if not df.empty:

        @st.cache_resource
        def create_vector_store(df):
            splitter = RecursiveCharacterTextSplitter(
                chunk_size=500, chunk_overlap=50
            )
            docs = [Document(page_content=t) for t in df["content"].tolist()]
            embeddings = HuggingFaceEmbeddings(
                model_name="sentence-transformers/all-MiniLM-L6-v2"
            )
            return FAISS.from_documents(docs, embeddings)

        st.info("⚙️ Creating vector store... (first run may take a minute)")
        vectorstore = create_vector_store(df)
        st.success("✅ Vector store ready!")

        query = st.text_input("💬 Ask a research question:")

        if query:
            with st.spinner("🔍 Searching relevant papers..."):
                results = vectorstore.similarity_search(query, k=3)

            context = "\n\n".join([r.page_content for r in results])
            prompt = f"""
            You are an expert research assistant.
            Use these arXiv paper abstracts to answer the question.
            Context:
            {context}

            Question: {query}
            Provide a clear, accurate, and concise answer.
            """

            model = genai.GenerativeModel("gemini-pro")

            with st.spinner("🤖 Generating answer..."):
                response = model.generate_content(prompt)

            st.markdown("### 🧠 Answer:")
            st.write(response.text)

            st.markdown("---")
            st.markdown("### 📚 Related Papers:")
            for i, r in enumerate(results):
                parts = r.page_content.split(" - ", 1)
                title = parts[0]
                abstract = parts[1] if len(
                    parts) > 1 else "No abstract available."
                st.markdown(f"**{i+1}. {title}**")
                st.markdown(f"{abstract[:500]}...")
                st.markdown("---")

    else:
        st.warning("⚠️ Could not load dataset. Please check your JSON file.")

else:
    st.warning("Please enter your Google AI API key to continue.")
