import os
from bs4 import BeautifulSoup
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

DATA_DIR = "echr_data"

def clean_html_file(filepath):
    """
    Διαβάζει ένα αρχείο HTML, αφαιρεί τα tags και επιστρέφει καθαρό κείμενο.
    """
    with open(filepath, "r", encoding="utf-8") as f:
        html_content = f.read()
        
    soup = BeautifulSoup(html_content, "html.parser")
    text = soup.get_text(separator="\n")
    
    clean_text = "\n".join([line.strip() for line in text.splitlines() if line.strip()])
    return clean_text

def load_and_chunk_documents():
    print("Ξεκινάει ο καθαρισμός και ο τεμαχισμός (chunking)...")
    
    CLEAN_DIR = "echr_clean_data"
    os.makedirs(CLEAN_DIR, exist_ok=True)
    
    for filename in os.listdir(DATA_DIR):
        if filename.endswith(".html"):
            html_path = os.path.join(DATA_DIR, filename)
            clean_text = clean_html_file(html_path)
            
            txt_filename = filename.replace(".html", ".txt")
            txt_path = os.path.join(CLEAN_DIR, txt_filename)
            
            with open(txt_path, "w", encoding="utf-8") as f:
                f.write(clean_text)
                
    print(f"Τα αρχεία καθαρίστηκαν και αποθηκεύτηκαν στο: {CLEAN_DIR}")

    loader = DirectoryLoader(CLEAN_DIR, glob="*.txt", loader_cls=TextLoader, loader_kwargs={'encoding': 'utf-8'})
    documents = loader.load()
    print(f"Φορτώθηκαν {len(documents)} έγγραφα στο LangChain.")

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000, 
        chunk_overlap=200,
    )
    
    chunks = text_splitter.split_documents(documents)
    print(f"Δημιουργήθηκαν {len(chunks)} chunks (κομμάτια) κειμένου συνολικά.")
    
    if chunks:
        print("\nΔείγμα από το πρώτο chunk που δημιουργήθηκε:")
        print("-" * 50)
        print(chunks[0].page_content[:300] + "...")
        print("-" * 50)
        
    return chunks

if __name__ == "__main__":
    chunks = load_and_chunk_documents()