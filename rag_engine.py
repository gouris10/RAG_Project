import os
os.environ["TF_USE_LEGACY_KERAS"] = "1" 

from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.llms import LlamaCpp
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough, RunnableParallel
from langchain_core.output_parsers import StrOutputParser

# --- CONFIG ---
VECTOR_DB_PATH = "./vector_store/faiss_index"
MODEL_PATH = "./models/mistral-7b-instruct-v0.1.Q4_K_M.gguf"

def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

def load_system():
    # 1. Load FAISS Index
    print("🧠 Loading Vector Database...")
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    vector_store = FAISS.load_local(VECTOR_DB_PATH, embeddings, allow_dangerous_deserialization=True)
    retriever = vector_store.as_retriever(search_kwargs={"k": 3})

    # 2. Load Local Mistral GGUF
    print("🦙 Loading Mistral Model...")
    llm = LlamaCpp(
        model_path=MODEL_PATH,
        temperature=0.3,
        n_ctx=2048,
        n_gpu_layers=0,   # CPU only 
        n_batch=128,      # Reduced batch size for 8GB RAM
        verbose=True
    )

    # 3. Define Prompt
    template = """Use the following pieces of context to answer the question at the end. 
    If you don't know the answer, just say that you don't know, don't try to make up an answer.
    
    Context: {context}
    
    Question: {question}
    Answer:"""
    
    prompt = PromptTemplate(template=template, input_variables=["context", "question"])

    # 4. Create Modern Chain (LCEL)
    qa_chain = (
        RunnableParallel({"context": retriever, "question": RunnablePassthrough()})
        | {
            "result": (
                {"context": lambda x: format_docs(x["context"]), "question": lambda x: x["question"]}
                | prompt
                | llm
                | StrOutputParser()
            ),
            "source_documents": lambda x: x["context"]
        }
    )
    
    return qa_chain