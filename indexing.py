import os
import pdfplumber
import re
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
# This is the line that fixed the error:
from langchain_core.documents import Document

# --- PATHS ---
DATA_FOLDER = "./data"
VECTOR_DB_PATH = "./vector_store/faiss_index"

def clean_text(text):
    """Basic cleaning to remove headers/footers/artifacts"""
    text = re.sub(r'ISBN\s+[0-9\-]+', '', text)
    text = re.sub(r'--- PAGE \d+ ---', '', text)
    return text

def load_pdfs():
    documents = []
    for filename in os.listdir(DATA_FOLDER):
        if filename.endswith(".pdf") and not filename.startswith("._"):
            pdf_path = os.path.join(DATA_FOLDER, filename)
            print(f" Processing {filename}...")
            
            with pdfplumber.open(pdf_path) as pdf:
                full_text = ""
                for page in pdf.pages:
                    text = page.extract_text()
                    if text: full_text += clean_text(text) + "\n"
                
                if full_text:
                    documents.append(Document(page_content=full_text, metadata={"source": filename}))
    return documents

def main():
    # 1. Load Data
    docs = load_pdfs()
    if not docs:
        print("No PDFs found in 'data/' folder.")
        return

    # 2. Chunk Data
    print("Chunking text...")
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    chunks = text_splitter.split_documents(docs)

    # 3. Create Vector Store (FAISS)
    print("Embedding data...")
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    
    vector_store = FAISS.from_documents(chunks, embeddings)
    vector_store.save_local(VECTOR_DB_PATH)
    print(f"Index saved to {VECTOR_DB_PATH}")

if __name__ == "__main__":
    main()