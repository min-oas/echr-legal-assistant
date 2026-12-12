# -*- coding: utf-8 -*-
"""
Παράγει τα δύο σχήματα που λείπουν από την πτυχιακή.

  Σχήμα 4.2  Κατανομή των υποθέσεων ανά άρθρο της Σύμβασης
  Σχήμα 5.3  Μέσος χρόνος απόκρισης ανά στάδιο της αλυσίδας

Χρήση:
    python make_figures.py 4.2    (χρειάζεται: pip install datasets)
    python make_figures.py 5.3    (χρειάζεται evaluation_raw.csv)
    python make_figures.py        (και τα δύο)

ΣΗΜΑΝΤΙΚΟ: το σχήμα 4.2 διαβάζει ΜΟΝΟ το split "train" του lex_glue/ecthr_a,
γιατί αυτό ακριβώς φορτώνει το createdb_new.py. Έτσι η κατανομή αντιστοιχεί
στο πραγματικό περιεχόμενο του ευρετηρίου σου και όχι σε ολόκληρο το dataset.
"""

import csv
import os
import sys
from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.family"] = "DejaVu Sans"
INK = "#1a1a1a"

ARTICLE_NAMES = {
    "2": "δικαίωμα στη ζωή",
    "3": "απαγόρευση βασανιστηρίων",
    "5": "προσωπική ελευθερία",
    "6": "δίκαιη δίκη",
    "8": "ιδιωτική και οικογενειακή ζωή",
    "9": "ελευθερία σκέψης και θρησκείας",
    "10": "ελευθερία έκφρασης",
    "11": "συνέρχεσθαι και συνεταιρίζεσθαι",
    "13": "πραγματική προσφυγή",
    "14": "απαγόρευση διακρίσεων",
    "34": "ατομικές προσφυγές",
    "38": "εξέταση της υπόθεσης",
    "46": "δεσμευτική ισχύς",
    "P1-1": "προστασία ιδιοκτησίας",
    "P1-3": "ελεύθερες εκλογές",
    "P4-2": "ελευθερία κίνησης",
    "P7-4": "ne bis in idem",
}


def figure_42():
    from datasets import load_dataset

    print('Φόρτωση lex_glue/ecthr_a, split="train" (όπως στο createdb_new.py)…')
    hf_token = os.getenv("HF_TOKEN")
    ds = load_dataset("lex_glue", "ecthr_a", split="train", token=hf_token)

    feat = ds.features["labels"]
    names = getattr(getattr(feat, "feature", feat), "names", None)

    counts = Counter()
    no_violation = 0
    multi = Counter()
    for row in ds:
        labs = row["labels"]
        if not labs:
            no_violation += 1
        multi[len(labs)] += 1
        for lab in labs:
            counts[names[lab] if names else str(lab)] += 1

    total = len(ds)
    print(f"\n{'=' * 64}")
    print(f"ΣΥΝΟΛΟ ΥΠΟΘΕΣΕΩΝ ΣΤΟ ΕΥΡΕΤΗΡΙΟ : {total}")
    print(f"Χωρίς καμία διαπιστωθείσα παραβίαση : {no_violation} "
          f"({100 * no_violation / total:.1f}%)")
    print(f"Μέσος αριθμός άρθρων ανά υπόθεση : "
          f"{sum(k * v for k, v in multi.items()) / total:.2f}")
    print(f"\nΚΑΤΑΝΟΜΗ ΑΝΑ ΑΡΘΡΟ (για το κείμενο του 4.2):")
    for art, n in counts.most_common():
        nm = ARTICLE_NAMES.get(str(art), "")
        print(f"  Άρθρο {str(art):<6} {n:>5}  {100 * n / total:5.1f}%  {nm}")
    print("=" * 64)

    items = counts.most_common()
    labels = [f"Άρθρο {a}" for a, _ in items]
    vals = [n for _, n in items]
    height = max(4.0, 0.42 * len(vals) + 1.8)

    fig, ax = plt.subplots(figsize=(9.0, height))
    ypos = list(range(len(vals)))[::-1]
    bars = ax.barh(ypos, vals, color="#4a7eb5", alpha=0.85,
                   edgecolor="none", height=0.66)
    ax.set_yticks(ypos)
    ax.set_yticklabels(labels, fontsize=9.5)
    for b, v in zip(bars, vals):
        ax.text(b.get_width() + max(vals) * 0.012,
                b.get_y() + b.get_height() / 2,
                f"{v}  ({100 * v / total:.1f}%)",
                va="center", fontsize=8.5, color="#55606b")
    ax.set_xlim(0, max(vals) * 1.18)
    ax.set_xlabel("Αριθμός υποθέσεων", fontsize=9.5, color="#55606b", labelpad=8)
    ax.set_title("Σχήμα 4.2  Κατανομή των υποθέσεων ανά άρθρο της Σύμβασης",
                 fontsize=10.5, color=INK, pad=14)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#c8ced4")
    ax.grid(axis="x", color="#e4e8ec", lw=0.8)
    ax.set_axisbelow(True)
    fig.text(0.5, 0.012,
             f"Σύνολο {total} υποθέσεων. Μια υπόθεση μπορεί να αφορά περισσότερα του ενός "
             f"άρθρα,\nοπότε το άθροισμα των ράβδων υπερβαίνει το σύνολο των υποθέσεων.",
             ha="center", fontsize=8.5, color="#55606b", style="italic")
    plt.tight_layout(rect=[0, 0.055, 1, 1])
    plt.savefig("sxima_4_2_katanomi_arthron.png", dpi=220, facecolor="white")
    print("\n→ sxima_4_2_katanomi_arthron.png")


def figure_53():
    rows = list(csv.DictReader(open("evaluation_raw.csv", encoding="utf-8-sig")))
    stages = [("χρ_μετάφρασης", "Μετάφραση\nερωτήματος", "#c87f42"),
              ("χρ_ανάκτησης", "Αναζήτηση\nFAISS", "#5a9e6f"),
              ("χρ_παραγωγής", "Παραγωγή\nαπάντησης", "#4a7eb5")]
    means = [sum(float(r[k]) for r in rows) / len(rows) for k, _, _ in stages]
    total = sum(means)

    print(f"\n{'=' * 64}\nΜΕΣΟΙ ΧΡΟΝΟΙ ΑΝΑ ΣΤΑΔΙΟ (για το κείμενο του 5.5.4):")
    for (k, lab, _), m in zip(stages, means):
        print(f"  {lab.replace(chr(10), ' '):<24} {m:7.3f} s   {100 * m / total:5.1f}%")
    print(f"  {'ΣΥΝΟΛΟ':<24} {total:7.3f} s")
    print("=" * 64)

    fig, ax = plt.subplots(figsize=(9.0, 3.3))
    left = 0
    for (k, lab, c), m in zip(stages, means):
        ax.barh([0], [m], left=left, color=c, alpha=0.88, height=0.40,
                edgecolor="white", lw=1.2)
        if m / total > 0.06:
            ax.text(left + m / 2, 0, f"{m:.2f}s", ha="center", va="center",
                    fontsize=10, color="white", weight="bold")
        ax.text(left + m / 2, 0.34, lab, ha="center", va="bottom",
                fontsize=9, color=c, weight="bold")
        left += m

    ax.text(total, -0.34, f"σύνολο {total:.2f}s", ha="right", va="top",
            fontsize=9.5, color=INK)
    ax.set_ylim(-0.72, 0.82)
    ax.set_xlim(0, total * 1.02)
    ax.set_yticks([])
    ax.set_xlabel("δευτερόλεπτα", fontsize=9.5, color="#55606b", labelpad=8)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color("#c8ced4")
    ax.set_title("Σχήμα 5.3  Μέσος χρόνος απόκρισης ανά στάδιο της αλυσίδας",
                 fontsize=10.5, color=INK, pad=16)
    fig.text(0.5, 0.02,
             "Η αναζήτηση στη διανυσματική βάση είναι πρακτικά αμελητέα· ο χρόνος "
             "καταναλώνεται\nστις δύο κλήσεις προς το γλωσσικό μοντέλο.",
             ha="center", fontsize=8.5, color="#55606b", style="italic")
    plt.tight_layout(rect=[0, 0.11, 1, 1])
    plt.savefig("sxima_5_3_xronos_ana_stadio.png", dpi=220, facecolor="white")
    print("→ sxima_5_3_xronos_ana_stadio.png")


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    if which in ("4.2", "all"):
        figure_42()
    if which in ("5.3", "all"):
        figure_53()
