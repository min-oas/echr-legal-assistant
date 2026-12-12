# -*- coding: utf-8 -*-
"""
Αξιολόγηση του ECHR Legal Assistant — Παράρτημα Β της πτυχιακής.

Αναπαράγει ακριβώς την αλυσίδα του app.py (ίδιο index, ίδια prompts, ίδιο k,
temperature=0) χωρίς να φορτώνει το Streamlit.

Τοποθέτησέ το δίπλα στο app.py και τρέξε:

    python run_evaluation.py

Παράγει:
    evaluation_raw.csv      αυτόματες μετρήσεις (χρόνοι, πηγές, ομοιότητες)
    evaluation_grading.md   φύλλο χειροκίνητης βαθμολόγησης
    evaluation_raw.json     τα ίδια σε μορφή json
"""

import csv
import json
import os
import statistics
import time

from dotenv import load_dotenv
from langchain_community.vectorstores import FAISS
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

# ════════════════════════════════════════════ ΡΥΘΜΙΣΕΙΣ (ίδιες με το app.py)
INDEX_PATH = "faiss_index_massive_new"
EMBED_MODEL = "text-embedding-3-small"
LLM_MODEL = "gpt-4o-mini"
K = 7
REPEATS = 3          # επαναλήψεις ανά ερώτημα για μέσο όρο χρόνου

load_dotenv()
if not os.getenv("OPENAI_API_KEY"):
    raise SystemExit("Δεν βρέθηκε το OPENAI_API_KEY στο .env")

# ════════════════════════════════════════════ PROMPTS (αντιγραφή από app.py)
TRANSLATE_PROMPT = ChatPromptTemplate.from_template("""
Translate the following legal query into English. 
Return ONLY the English translation, no other text, quotes, or explanation.
Query: {input}
""")

ANSWER_PROMPT = ChatPromptTemplate.from_template("""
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

REFUSAL_MARK = "Λυπάμαι, αλλά απαντώ μόνο σε ερωτήσεις για το ΕΔΔΑ"

# ════════════════════════════════════════════ ΕΡΩΤΗΜΑΤΑ
QUESTIONS = [
    (1,  "Κ1", "Τι προστατεύει το άρθρο 8 της Σύμβασης;"),
    (2,  "Κ1", "Ποιο είναι το περιεχόμενο του δικαιώματος σε δίκαιη δίκη;"),
    (3,  "Κ1", "Τι σημαίνει απαγόρευση απάνθρωπης ή εξευτελιστικής μεταχείρισης;"),
    (4,  "Κ2", "Πότε είναι νόμιμος ο περιορισμός στις διαδηλώσεις;"),
    (5,  "Κ2", "Υπό ποιες προϋποθέσεις επιτρέπεται η παρακολούθηση επικοινωνιών;"),
    (6,  "Κ2", "Πότε δικαιολογείται η κράτηση αλλοδαπού ενόψει απέλασης;"),
    (7,  "Κ2", "Ποια κριτήρια κρίνουν αν η διάρκεια μιας δίκης ήταν εύλογη;"),
    (8,  "Κ3", "Ποια η σχέση μεταξύ ελευθερίας έκφρασης και προστασίας της τιμής;"),
    (9,  "Κ3", "Πότε η απέλαση παραβιάζει ταυτόχρονα τα άρθρα 3 και 8;"),
    (10, "Κ3", "Πώς σταθμίζει το Δικαστήριο το δικαίωμα στην ιδιωτική ζωή έναντι "
               "της δημόσιας ασφάλειας;"),
    (11, "Κ4", "Ποιο είναι το ύψος του κατώτατου μισθού στην Ελλάδα;"),
    (12, "Κ4", "Τι αποφάσισε το Δικαστήριο για τη φορολόγηση κρυπτονομισμάτων;"),
    (13, "Κ4", "Πόσες δόσεις έχει η ρύθμιση οφειλών προς την εφορία;"),
]

CAT_NAMES = {"Κ1": "Ερωτήματα γενικής αρχής",
             "Κ2": "Ερωτήματα προϋποθέσεων",
             "Κ3": "Συγκριτικά και σύνθετα ερωτήματα",
             "Κ4": "Ερωτήματα ελέγχου εκτός πεδίου"}

# ════════════════════════════════════════════ ΦΟΡΤΩΣΗ
print(f"Φόρτωση ευρετηρίου από «{INDEX_PATH}»…")
embeddings = OpenAIEmbeddings(model=EMBED_MODEL)
db = FAISS.load_local(INDEX_PATH, embeddings, allow_dangerous_deserialization=True)
print(f" -> {db.index.ntotal} διανύσματα στο ευρετήριο\n")

llm = ChatOpenAI(model=LLM_MODEL, temperature=0)
translator_chain = TRANSLATE_PROMPT | llm | StrOutputParser()
answer_chain = ANSWER_PROMPT | llm | StrOutputParser()


def one_pass(greek_query):
    t0 = time.perf_counter()
    english = translator_chain.invoke({"input": greek_query}).strip()
    t1 = time.perf_counter()

    scored = db.similarity_search_with_score(english, k=K)
    t2 = time.perf_counter()

    context_text = "\n\n".join(d.page_content for d, _ in scored)
    answer = answer_chain.invoke({"context": context_text, "input": greek_query})
    t3 = time.perf_counter()

    return {"english": english, "answer": answer.strip(), "scored": scored,
            "t_translate": t1 - t0, "t_retrieve": t2 - t1,
            "t_generate": t3 - t2, "t_total": t3 - t0}


# ════════════════════════════════════════════ ΕΚΤΕΛΕΣΗ
rows, report = [], []

for num, cat, q in QUESTIONS:
    print(f"[{num:>2}/13] {q[:60]}")
    runs = [one_pass(q) for _ in range(REPEATS)]
    last = runs[-1]

    def avg(key):
        return statistics.mean(r[key] for r in runs)

    def sd(key):
        return statistics.stdev([r[key] for r in runs]) if len(runs) > 1 else 0.0

    sources = [d.metadata.get("source", "?") for d, _ in last["scored"]]
    scores = [round(float(s), 4) for _, s in last["scored"]]
    uniq = len(set(sources))
    refused = REFUSAL_MARK in last["answer"]

    rows.append({
        "αρ": num,
        "κατηγορία": cat,
        "ερώτημα": q,
        "μετάφραση": last["english"],
        "πηγές": " | ".join(sources),
        "μοναδικές_υποθέσεις": uniq,
        "διπλότυπα": K - uniq,
        "απόσταση_min": min(scores),
        "απόσταση_max": max(scores),
        "αποστάσεις": " | ".join(map(str, scores)),
        "άρνηση": "ΝΑΙ" if refused else "ΟΧΙ",
        "χρ_μετάφρασης": round(avg("t_translate"), 3),
        "χρ_ανάκτησης": round(avg("t_retrieve"), 4),
        "χρ_παραγωγής": round(avg("t_generate"), 3),
        "χρ_συνολικός": round(avg("t_total"), 3),
        "τυπ_απόκλιση": round(sd("t_total"), 3),
        "μήκος_απάντησης": len(last["answer"].split()),
        # ↓ ΣΥΜΠΛΗΡΩΝΕΙΣ ΕΣΥ από το evaluation_grading.md
        "σχετικά_από_7": "",
        "πιστότητα": "",
        "παρατηρήσεις": "",
    })

    report.append(f"\n\n{'=' * 78}\nΕΡΩΤΗΜΑ {num} — {CAT_NAMES[cat]}\n{'=' * 78}\n")
    report.append(f"**Ελληνικά:** {q}\n\n**Μετάφραση:** {last['english']}\n")
    report.append(f"\n**Χρόνος** {avg('t_total'):.2f}s "
                  f"(μετάφραση {avg('t_translate'):.2f} · "
                  f"ανάκτηση {avg('t_retrieve'):.3f} · "
                  f"παραγωγή {avg('t_generate'):.2f})  |  "
                  f"**Μοναδικές υποθέσεις** {uniq}/7  |  "
                  f"**Άρνηση** {'ΝΑΙ' if refused else 'ΟΧΙ'}\n")

    report.append("\n---\n\n### ΑΝΑΚΤΗΘΕΝΤΑ ΑΠΟΣΠΑΣΜΑΤΑ\n")
    report.append("Σημείωσε [x] όσα απαντούν ουσιαστικά στο ερώτημα.\n"
                  "Κριτήριο: αν το αφαιρούσες, θα χειροτέρευε η απάντηση;\n")
    for i, (d, s) in enumerate(last["scored"], 1):
        src = d.metadata.get("source", "?")
        body = " ".join(d.page_content.split())
        report.append(f"\n- [ ] **{i}. {src}** · απόσταση {float(s):.4f}\n"
                      f"  > {body[:430]}…\n")
    report.append("\n**ΣΧΕΤΙΚΑ: ___ / 7**\n")

    report.append("\n---\n\n### ΠΑΡΑΓΟΜΕΝΗ ΑΠΑΝΤΗΣΗ\n\n")
    report.append(last["answer"] + "\n")
    report.append("\n**ΠΙΣΤΟΤΗΤΑ** — κάθε ισχυρισμός τεκμηριώνεται στα παραπάνω αποσπάσματα;\n"
                  "`ΝΑΙ` όλοι · `ΜΕΡΙΚΩΣ` κάποιοι προέρχονται από τη γνώση του μοντέλου · "
                  "`ΟΧΙ` υπάρχει αντίφαση με τις πηγές → **____**\n")
    report.append("\n**ΠΑΡΑΤΗΡΗΣΕΙΣ:** \n")

with open("evaluation_raw.csv", "w", newline="", encoding="utf-8-sig") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)

with open("evaluation_grading.md", "w", encoding="utf-8") as f:
    f.write("# Φύλλο χειροκίνητης βαθμολόγησης\n\n"
            "Διάβασε τα αποσπάσματα, σημείωσε τα σχετικά, κρίνε την πιστότητα.\n"
            "Μετέφερε τα δύο νούμερα στις αντίστοιχες στήλες του evaluation_raw.csv.\n")
    f.write("".join(report))

with open("evaluation_raw.json", "w", encoding="utf-8") as f:
    json.dump(rows, f, ensure_ascii=False, indent=2)

tot = [r["χρ_συνολικός"] for r in rows]
dup = [r["διπλότυπα"] for r in rows]
ref = sum(1 for r in rows if r["άρνηση"] == "ΝΑΙ")
print(f"\n{'-' * 60}")
print(f"Μέσος συνολικός χρόνος     : {statistics.mean(tot):.2f}s "
      f"(εύρος {min(tot):.2f}-{max(tot):.2f}, σ={statistics.stdev(tot):.2f})")
print(f"Μέσα διπλότυπα ανά ερώτημα : {statistics.mean(dup):.1f}/7")
print(f"Ενεργοποιήσεις άρνησης     : {ref}/13  (αναμένονται 3, στα ερωτήματα 11-13)")
print("\nΑρχεία: evaluation_raw.csv · evaluation_grading.md · evaluation_raw.json")
