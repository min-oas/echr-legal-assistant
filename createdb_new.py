import os
import time
from dotenv import load_dotenv
from datasets import load_dataset
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from tqdm import tqdm

load_dotenv()

def build_massive_database():
    print("Loading dataset...")
    hf_token = os.getenv("HF_TOKEN")
    dataset = load_dataset("lex_glue", "ecthr_a", split="train", token=hf_token)
    print(f" -> Found {len(dataset)} cases to process!")
    
    print("\nPreparing documents...")
    documents = []
    for i, item in enumerate(tqdm(dataset, desc="Formatting Cases")):
        text = "\n".join(item["text"]) if isinstance(item["text"], list) else str(item["text"])
        doc = Document(page_content=text, metadata={"source": f"Case {i}"})
        documents.append(doc)

    print("\n3. Chunking...")
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = text_splitter.split_documents(documents)
    print(f" -> Created {len(chunks)} chunks in total!")

    print("\nEmbedding and Saving with FAISS...")
    embeddings_model = OpenAIEmbeddings(model="text-embedding-3-small")
    
    db = None
    already_processed = 0
    index_path = "faiss_index_massive_new"
    
    if os.path.exists(index_path) and os.path.exists(os.path.join(index_path, "index.faiss")):
        print(" -> Found existing database. Resuming...")
        db = FAISS.load_local(index_path, embeddings_model, allow_dangerous_deserialization=True)
        already_processed = db.index.ntotal 
        print(f" -> {already_processed} chunks already processed. Resuming from there!")
    
    batch_size = 100
    
    # Checkpoint
    for i in tqdm(range(already_processed, len(chunks), batch_size), desc="Embedding Chunks"):
        batch = chunks[i : i + batch_size]
        
        try:
            if db is None:
                db = FAISS.from_documents(batch, embeddings_model)
            else:
                db.add_documents(batch)
            
            # Progress every 1000 chunks
            if i > already_processed and i % 1000 == 0:
                db.save_local(index_path)
            
            # 1 second delay 
            time.sleep(1)

        except Exception as e:
            print(f"\n -> Error at chunk {i}: {e}")
            if db is not None:
                db.save_local(index_path)
            raise e

    print("\n5. Saving FINAL FAISS index to disk...")
    if db is not None:
        db.save_local(index_path)
    print("\nSUCCESS! The legal database is ready!")

if __name__ == "__main__":
    build_massive_database()