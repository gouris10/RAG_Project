import os
import shutil
import pdfplumber
import re
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document

# --- CONFIGURATION ---
PDF_FILE = "/Users/sahilsutar/Desktop/Project K12/NCERT books/Class 1/English/aemr1dd/aemr101.pdf"
DB_PATH = "./ncert_chroma_db"

def clean_text(text):
    """Cleans the text while avoiding regex syntax errors."""
    if not text: 
        return ""

    # 1. Remove the tags
    text = re.sub(r'\\', '', text)
    
    # 2. Remove ISBNs
    text = re.sub(r'ISBN\s+[0-9\-]+', '', text)
    
    # 3. Remove "PAGE X" markers
    text = re.sub(r'--- PAGE \d+ ---', '', text)

    # 4. Remove generic headers
    noise_phrases = [
        "National Council of Educational Research and Training",
        "Textbook of English", 
        "Rationalised 2023-24"
    ]
    for phrase in noise_phrases:
        text = re.sub(phrase, '', text, flags=re.IGNORECASE)

    return text

def get_chunks():
    print(f"📄 Processing {PDF_FILE}...")
    
    if not os.path.exists(PDF_FILE):
        print(f"❌ Error: The file '{PDF_FILE}' was not found in this folder.")
        return []

    full_text = []
    with pdfplumber.open(PDF_FILE) as pdf:
        for page in pdf.pages:
            # Crop top and bottom 50 pixels to remove headers/footers
            bbox = (0, 50, page.width, page.height - 50)
            try:
                text = page.within_bbox(bbox).extract_text()
                if text: 
                    cleaned = clean_text(text)
                    full_text.append(cleaned)
            except: 
                continue
            
    raw_text = "\n\n".join(full_text)
    
    if not raw_text:
        return []
    
    print("✂️ Chunking text...")
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    text_chunks = splitter.split_text(raw_text)
    
    # Wrap strings in Document objects for Chroma
    docs = [Document(page_content=t, metadata={"source": PDF_FILE}) for t in text_chunks]
    return docs

def main():
    # Clear old database to start fresh
    if os.path.exists(DB_PATH):
        shutil.rmtree(DB_PATH)

    docs = get_chunks()
    
    if not docs:
        print("❌ No text extracted. Check if your PDF is corrupted or empty.")
        return

    print(f"✅ Generated {len(docs)} chunks.")

    print("🧠 Loading Embedding Model")
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

    print("💾 Creating Vector Database...")
    vector_store = Chroma.from_documents(
        documents=docs,
        embedding=embeddings,
        persist_directory=DB_PATH
    )
    
    print(f"🎉 Success! Database saved to '{DB_PATH}'")
    
    # Test Search
    print("\n--- TEST SEARCH: 'Mridang' ---")
    results = vector_store.similarity_search("Mridang", k=1)
    if results:
        print(f"Found: {results[0].page_content[:200]}...")
    else:
        print("No results found for test query.")

if __name__ == "__main__":
    main()