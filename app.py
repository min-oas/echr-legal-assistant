import streamlit as st
import os
import uuid
import random
from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# Config
st.set_page_config(page_title="ECHR Legal Assistant", layout="wide")

# Style
hide_st_style = """
    <style>
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    </style>
"""
st.markdown(hide_st_style, unsafe_allow_html=True)

# Env
load_dotenv()
if not os.getenv("OPENAI_API_KEY"):
    st.error("Δεν βρέθηκε το OPENAI_API_KEY!")
    st.stop()

# DB
@st.cache_resource
def load_vector_store():
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    return FAISS.load_local(
        "faiss_index_massive_new", 
        embeddings, 
        allow_dangerous_deserialization=True
    )

db = load_vector_store()

# RAG
retriever = db.as_retriever(search_kwargs={"k": 7}) 
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

# Prompts
translate_prompt = ChatPromptTemplate.from_template("""
Translate the following legal query into English. 
Return ONLY the English translation, no other text, quotes, or explanation.
Query: {input}
""")
translator_chain = translate_prompt | llm | StrOutputParser()

answer_prompt = ChatPromptTemplate.from_template("""
Είσαι ένας εξειδικευμένος νομικός βοηθός για το Ευρωπαϊκό Δικαστήριο Δικαιωμάτων του Ανθρώπου (ΕΔΔΑ). 

ΟΔΗΓΙΕΣ:
1. Απάντησε στην ερώτηση καθαρά, άμεσα και νομικά, χρησιμοποιώντας τις γνώσεις σου για τη νομολογία του ΕΔΔΑ.
2. Αν το Context περιέχει χρήσιμες πληροφορίες, χρησιμοποίησέ τες για να διαμορφώσεις την απάντησή σου, αλλά ΑΠΑΓΟΡΕΥΕΤΑΙ να σχολιάσεις, να ερμηνεύσεις ή να κάνεις περίληψη του Context μέσα στο κείμενό σου.
3. Μην χρησιμοποιείς ποτέ φράσεις όπως "Σύμφωνα με τα αποσπάσματα", "Στο Context βλέπουμε", "Για παράδειγμα στην υπόθεση..." κ.λπ. 
4. Δώσε μόνο την τελική, αντικειμενική νομική απάντηση.
5. Αν η ερώτηση είναι άσχετη με τα νομικά/ΕΔΔΑ, πες: "Λυπάμαι, αλλά απαντώ μόνο σε ερωτήσεις για το ΕΔΔΑ."

Context:
{context}

Ερώτηση: {input}
""")
answer_chain = answer_prompt | llm | StrOutputParser()

# State
if "chat_sessions" not in st.session_state:
    init_id = str(uuid.uuid4())
    st.session_state.chat_sessions = {init_id: {"title": "Νέα Συνομιλία", "messages": []}}
    st.session_state.current_session = init_id

def new_chat():
    new_id = str(uuid.uuid4())
    st.session_state.chat_sessions[new_id] = {"title": "Νέα Συνομιλία", "messages": []}
    st.session_state.current_session = new_id

def delete_chat(session_id):
    if session_id in st.session_state.chat_sessions:
        del st.session_state.chat_sessions[session_id]
    if not st.session_state.chat_sessions:
        new_chat()
    elif session_id == st.session_state.current_session:
        st.session_state.current_session = list(st.session_state.chat_sessions.keys())[-1]

# Sidebar
with st.sidebar:
    st.title("ECHR AI Base")
    
    if st.button("Νέα Συνομιλία", use_container_width=True):
        new_chat()
        st.rerun()
        
    st.divider()
    
    # Read Me Section
    with st.expander("Important Information", expanded=False):
        st.markdown("""
        **Τι προσφέρει το σύστημα;**  
        Αποτελεί έναν AI νομικό βοηθό, για την άμεση αναζήτηση και ανάλυση της νομολογίας του Ευρωπαϊκού Δικαστηρίου Δικαιωμάτων του Ανθρώπου (ΕΔΔΑ) σε πραγματικό χρόνο.

        **Σε ποιον απευθύνεται;**  
        Σε νομικούς, δικηγόρους, ερευνητές και φοιτητές που επιθυμούν άμεση πρόσβαση στη νομολογία του ΕΔΔΑ.

        **Πηγές & Δεδομένα:**  
        Αντλεί πληροφορίες από το ανοιχτό dataset **LexGLUE (ECtHR Task A)**. Περιλαμβάνει πάνω από 9.000 πραγματικά περιστατικά από αποφάσεις του Δικαστηρίου.

        **Χρονικό Διάστημα:**  
        Καλύπτει το σύνολο της ιστορικής νομολογίας του dataset έως και την ημερομηνία δημιουργίας του (περίπου 2021).
        """)
        
    st.divider()
    st.markdown("### Ιστορικό")
    
    for session_id, session_data in list(st.session_state.chat_sessions.items()):
        col1, col2 = st.columns([4, 1])
        with col1:
            if st.button(session_data["title"], key=f"btn_{session_id}", use_container_width=True):
                st.session_state.current_session = session_id
                st.rerun()
        with col2:
            if st.button("X", key=f"del_{session_id}"):
                delete_chat(session_id)
                st.rerun()

# UI
st.title("ECHR Legal Assistant")
current_session_id = st.session_state.current_session
session_messages = st.session_state.chat_sessions[current_session_id]["messages"]

# History
for message in session_messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        
        # UI Sources
        if message.get("sources"):
            with st.expander("Δείτε τα σχετικά αποσπάσματα"):
                for i, doc in enumerate(message["sources"]):
                    case_id = doc.metadata.get("source", "Άγνωστο Έγγραφο")
                    # Clickable link (Opens in new tab by default in Markdown)
                    hudoc_url = "https://hudoc.echr.coe.int/eng"
                    st.markdown(f"**Απόσπασμα {i+1} | [📜 {case_id}]({hudoc_url})**")
                    st.write(doc.page_content[:500] + "...") 
                    st.divider()

# Starters
starter_prompts = [
    "Πώς προστατεύεται το δικαίωμα σε δίκαιη δίκη (Άρθρο 6);",
    "Ποια είναι τα όρια της ελευθερίας της έκφρασης (Άρθρο 10);",
    "Πότε δικαιολογείται η απέλαση ενός αλλοδαπού (Άρθρο 3 & 8);",
    "Τι ισχύει για τις απαλλοτριώσεις και τη δίκαιη αποζημίωση;",
    "Ποιες είναι οι θετικές υποχρεώσεις του κράτους (Άρθρο 2);",
    "Πώς ορίζεται η απάνθρωπη ή εξευτελιστική μεταχείριση (Άρθρο 3);",
    "Προστατεύεται το περιβάλλον βάσει της ιδιωτικής ζωής (Άρθρο 8);",
    "Ποιες προϋποθέσεις δικαιολογούν την προσωρινή κράτηση (Άρθρο 5);",
    "Πώς εξετάζει το ΕΔΔΑ τις υποθέσεις διακρίσεων (Άρθρο 14);",
    "Πότε είναι νόμιμος ο περιορισμός στις διαδηλώσεις (Άρθρο 11);",
    "Πώς αντιμετωπίζεται η παρακολούθηση επικοινωνιών στο διαδίκτυο;"
]

# Trigger
if "trigger_prompt" not in st.session_state:
    st.session_state.trigger_prompt = None

prompt_input = st.chat_input("Ρωτήστε για τη νομολογία...")

# Condition
if not session_messages and not st.session_state.trigger_prompt:
    st.markdown("Γεια σας. Είμαι ο νομικός σας βοηθός για τη νομολογία του ΕΔΔΑ. Πώς μπορώ να σας βοηθήσω;")
    
    # Lock
    if "starters" not in st.session_state.chat_sessions[current_session_id]:
        st.session_state.chat_sessions[current_session_id]["starters"] = random.sample(starter_prompts, 3)
        
    starters = st.session_state.chat_sessions[current_session_id]["starters"]
    
    # Render
    for i, starter in enumerate(starters):
        if st.button(starter, key=f"btn_start_{current_session_id}_{i}"):
            st.session_state.trigger_prompt = starter
            st.rerun()

# Input
active_prompt = prompt_input or st.session_state.trigger_prompt

# Run
if active_prompt:
    
    # Reset
    st.session_state.trigger_prompt = None
    
    # Title
    if not session_messages:
        short_title = active_prompt[:20] + "..." if len(active_prompt) > 20 else active_prompt
        st.session_state.chat_sessions[current_session_id]["title"] = short_title
        
    session_messages.append({"role": "user", "content": active_prompt})
    
    with st.chat_message("user"):
        st.markdown(active_prompt)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                # Translate
                english_query = translator_chain.invoke({"input": active_prompt})
                
                # Fetch
                docs = retriever.invoke(english_query)
                context_text = "\n\n".join([d.page_content for d in docs])
                
                # Generate
                answer = answer_chain.invoke({
                    "context": context_text, 
                    "input": active_prompt
                })
                
                st.markdown(answer)
                
                # Check
                is_refusal = "Δεν βρήκα σχετική νομολογία" in answer or "Λυπάμαι, αλλά απαντώ μόνο" in answer
                
                # Sources
                if not is_refusal:
                    with st.expander("Δείτε τα σχετικά αποσπάσματα"):
                        for i, doc in enumerate(docs):
                            case_id = doc.metadata.get("source", "Άγνωστο Έγγραφο")
                            hudoc_url = "https://hudoc.echr.coe.int/eng"
                            st.markdown(f"**Απόσπασμα {i+1} | [📜 {case_id}]({hudoc_url})**")
                            st.write(doc.page_content[:500] + "...") 
                            st.divider()

                # Save
                session_messages.append({
                    "role": "assistant", 
                    "content": answer,
                    "sources": docs if not is_refusal else []
                })
                st.rerun()
            except Exception as e:
                st.error(f"Σφάλμα: {e}")