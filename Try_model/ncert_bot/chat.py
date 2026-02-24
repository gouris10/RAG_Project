import os
import sys
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

# --- CONFIGURATION ---
# This must match the folder name you created in build_db.py
DB_PATH = "./ncert_chroma_db"

# 🔑 PASTE YOUR KEY BELOW
os.environ["GOOGLE_API_KEY"] = "AIzaSyAnR1XR2eVKFpIU8hHDeczEBm6L0g64wZQ"

def format_docs(docs):
    """Combines multiple retrieved chunks into one block of text."""
    return "\n\n".join(doc.page_content for doc in docs)

def main():
    # 1. Load the "Brain" (Embedding Model)
    # We use the same model as build_db.py to ensure the numbers match
    print("🧠 Loading local embedding model...")
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

    # 2. Connect to the Database
    if not os.path.exists(DB_PATH):
        print("❌ Error: Database folder not found. Did you run build_db.py?")
        return

    vector_store = Chroma(
        persist_directory=DB_PATH, 
        embedding_function=embeddings
    )
    
    # 3. Create the Retriever
    # 'k=3' means "Get the top 3 most relevant paragraph chunks"
    retriever = vector_store.as_retriever(search_kwargs={"k": 3})

    # 4. Initialize Gemini (The Answer Generator)
    llm = ChatGoogleGenerativeAI(model="gemini-flash-latest")

    # 5. Define the Prompt (The Instructions)
    template = """You are a helpful tutor for Class 1 students.
    Answer the question based ONLY on the following context from the NCERT textbook.
    If the answer is not in the context, say "I cannot find that in the book."

    Context:
    {context}

    Question: 
    {question}

    Answer:"""
    
    prompt = ChatPromptTemplate.from_template(template)

    # 6. Build the RAG Chain
    rag_chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )

    # 7. Start the Chat Loop
    print("\n✅ RAG Bot is Ready! (Type 'quit' to exit)\n")
    
    while True:
        try:
            query = input("You: ")
            if query.lower() in ["quit", "exit", "q"]:
                break
            
            print("🤖 Reading book & thinking...", end="\r")
            response = rag_chain.invoke(query)
            
            # Clear the "thinking" line
            sys.stdout.write("\033[K") 
            print(f"Bot: {response}\n")
            
        except Exception as e:
            print(f"Error: {e}")

if __name__ == "__main__":
    main()