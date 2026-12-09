"""Lab 03 - Chaotic Text Generator : banc d'essai + comparaison HMM SUPERVISE vs NON SUPERVISE (Baum-Welch).
Lancer :  streamlit run app.py
"""
import json
import os
import random
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from src.baum_welch import _confusion, map_states, supervised_to_array, tagging_accuracy, train_unsupervised, v_measure
from src.pipeline import HMM, NGramGenerator, generation_metrics, load_tagged, split_by_document

st.set_page_config(page_title="Chaotic Text Generator", layout="wide")
st.title("Chaotic Text Generator - HMM supervisé vs non supervisé")
st.warning("Le corpus est synthétique et la grammaire minuscule. Des métriques comme « structure valide » sont définies "
           "par rapport à ce corpus et ne mesurent pas la qualité de l'anglais réel. "
           "(The corpus is synthetic and the grammar is tiny. Metrics such as valid tag pattern are defined relative "
           "to this corpus and do not measure the quality of real English.)")

MODELS = {
    "sup": "HMM supervisé (états = tags)",
    "sup_split": "HMM supervisé, états découpés par rôle (S/O/P)",
    "bw": "HMM non supervisé (Baum-Welch, texte seul)",
    "ngram": "Trigramme (référence)",
}


# ------------------------------------------------------------------ chargement et entrainement (une seule fois)
@st.cache_resource
def get_base():
    docs = load_tagged()
    train, test = split_by_document(docs)
    tags = sorted({t for _, ts in train for t in ts})
    sup, sup_split = HMM(train), HMM(train, split_states=True)
    ng = NGramGenerator([w for w, _ in train])
    patterns = {" ".join(t) for _, t in train}
    return docs, train, test, tags, sup, sup_split, ng, patterns


@st.cache_resource
def get_bw(K, restarts):
    _, train, _, tags, *_ = get_base()
    model, hist, lls = train_unsupervised([w for w, _ in train], K=K, n_restarts=restarts, n_iter=80)
    many, one = map_states(model, train, tags)
    return model, hist, lls, many, one


docs, train, test, tags, sup, sup_split, ng, patterns = get_base()
train_text, test_text = [w for w, _ in train], [w for w, _ in test]


def tokenize(text):
    return re.findall(r"\w+|[^\w\s]", text.lower())


def generate(key, n, T, seed, bw_pack=None):
    """Retourne (DataFrame, metriques) pour n phrases."""
    rng = random.Random(int(seed))
    rows, samples = [], []
    for _ in range(n):
        if key in ("sup", "sup_split"):
            words, tg = (sup if key == "sup" else sup_split).sample_sentence(rng, T)
            states = " ".join(tg)
        elif key == "bw":
            model, _, _, many, _ = bw_pack
            words, st_ids = model.sample(rng, T)
            tg = sup_split.viterbi(words)                      # tags de reference (juge) pour la validite
            states = " ".join(f"s{s}" for s in st_ids) + "  |  " + " ".join(many[s] for s in st_ids)
        else:
            words = ng.sample_sentence(rng, T)
            tg = sup_split.viterbi(words)
            states = " ".join(tg)
        valid = " ".join(tg) in patterns
        rows.append({"phrase": " ".join(words), "états cachés / tags": states, "structure valide": "✓" if valid else "✗"})
        samples.append((words, tg))
    tagger = sup if key in ("sup", "sup_split") else sup_split
    return pd.DataFrame(rows), generation_metrics(samples, train, tagger)


def metrics_row(m):
    c = st.columns(4)
    c[0].metric("Structure valide", f"{m['valid_tag_pattern']:.1%}")
    c[1].metric("Sujet-verbe plausible", f"{m['plausible_subject_verb']:.1%}")
    c[2].metric("Nouveauté", f"{m['novel_sentences']:.1%}")
    c[3].metric("Distinct-2", f"{m['distinct_2']:.3f}")


tab_gen, tab_tag, tab_cmp = st.tabs(["Générateur", "Tagger (Viterbi)", "Comparaison supervisé / non supervisé"])

# ================================================================== 1. generateur
with tab_gen:
    st.subheader("Panneau de contrôle")
    c1, c2, c3, c4 = st.columns(4)
    key = c1.selectbox("Modèle", list(MODELS), format_func=MODELS.get)
    temperature = c2.slider("Température", 0.3, 3.0, 1.0, 0.1)
    seed = c3.number_input("Graine aléatoire", 0, 10_000, 42)
    n = c4.slider("Nombre de phrases", 10, 500, 100, 10)
    bw_pack = None
    if key == "bw":
        K = st.slider("Nombre d'états cachés K de Baum-Welch (6 = nb de tags, 12 = nb d'états par rôle)", 4, 16, 12)
        with st.spinner("Entraînement Baum-Welch sur le texte seul..."):
            bw_pack = get_bw(K, 5)
    if st.button("Générer", type="primary"):
        st.session_state["gen"] = (key, generate(key, n, temperature, seed, bw_pack), MODELS[key], temperature)
    if "gen" in st.session_state:
        _, (df, m), label, T = st.session_state["gen"]
        st.markdown(f"**{label}** - température {T}, {len(df)} phrases")
        st.markdown("#### Métriques du lot")
        metrics_row(m)
        st.markdown("#### Phrases")
        st.dataframe(df, height=380)
        st.download_button("Télécharger en CSV", df.to_csv(index=False).encode("utf-8"), "phrases_generees.csv", "text/csv")
        st.caption("Pour le modèle non supervisé, les états sont anonymes (s0, s1...) ; le tag affiché après « | » est le tag "
                   "majoritaire de l'état, calculé uniquement pour l'évaluation. La validité est jugée avec le Viterbi du "
                   "HMM supervisé comme tagueur de référence.")

# ================================================================== 2. tagger
with tab_tag:
    st.subheader("Étiqueter une phrase")
    text = st.text_input("Phrase en anglais (mots du corpus, ex. : the old dogs watch the birds .)", "the old dogs watch the birds .")
    words = tokenize(text)
    if words:
        unknown = [w for w in words if w not in sup.vocab]
        if unknown:
            st.warning(f"Mot(s) hors vocabulaire : {', '.join(unknown)}. Le tag proposé pour ces mots est peu fiable "
                       f"(le modèle ne les a jamais vus).")
        K_t = st.session_state.get("K_tag", 12)
        bw_t = get_bw(K_t, 5)
        pred_sup = sup.viterbi(words)
        pred_bw = bw_t[0].viterbi_states(words)
        df_t = pd.DataFrame({"mot": words, "HMM supervisé (tag)": pred_sup,
                             f"Baum-Welch K={K_t} (état)": [f"s{s}" for s in pred_bw],
                             "Baum-Welch (tag majoritaire de l'état)": [bw_t[3][s] for s in pred_bw]}).T
        st.dataframe(df_t)
        st.caption("Le supervisé a vu des tags à l'entraînement ; Baum-Welch n'a vu que du texte : ses états n'ont pas de nom, "
                   "on les traduit en tags seulement pour comparer.")

# ================================================================== 3. comparaison
with tab_cmp:
    st.subheader("Deux vues du même corpus")
    a, b = st.columns(2)
    a.markdown("**Avec tags → apprentissage supervisé** (comptage)")
    a.dataframe(pd.DataFrame({"phrase": [" ".join(w) for w, _ in train[:4]], "tags": [" ".join(t) for _, t in train[:4]]}))
    b.markdown("**Texte seul → apprentissage non supervisé** (Baum-Welch)")
    b.dataframe(pd.DataFrame({"phrase": [" ".join(w) for w, _ in train[:4]]}))

    st.subheader("Comparer les modèles aux mêmes réglages")
    c1, c2, c3, c4 = st.columns(4)
    K = c1.slider("K (états de Baum-Welch)", 4, 16, 12, key="K_cmp")
    restarts = c2.slider("Redémarrages EM", 1, 8, 5)
    T_cmp = c3.slider("Température", 0.3, 3.0, 1.0, 0.1, key="T_cmp")
    n_cmp = c4.slider("Phrases par modèle", 100, 500, 500, 100)
    st.session_state["K_tag"] = K
    pack = get_bw(K, restarts)
    bw_model, hist, lls, many, one = pack

    sa_plain, sa_split = supervised_to_array(sup), supervised_to_array(sup_split)
    rows = []
    for k_, label in (("sup", "Supervisé (6 états)"), ("sup_split", "Supervisé role-split (12 états)"),
                      ("bw", f"Baum-Welch K={K}"), ("ngram", "Trigramme")):
        _, m = generate(k_, n_cmp, T_cmp, 42, pack)
        ppl = {"sup": sa_plain, "sup_split": sa_split, "bw": bw_model}.get(k_)
        rows.append({"Modèle": label, "Données vues": "mots + tags" if k_.startswith("sup") else "texte seul",
                     "Structure valide": m["valid_tag_pattern"], "Sujet-verbe plausible": m["plausible_subject_verb"],
                     "Nouveauté": m["novel_sentences"], "Distinct-2": m["distinct_2"],
                     "Perplexité test": ppl.perplexity(test_text) if ppl else None})
    st.dataframe(pd.DataFrame(rows).style.format({"Structure valide": "{:.1%}", "Sujet-verbe plausible": "{:.1%}",
                                                  "Nouveauté": "{:.1%}", "Distinct-2": "{:.3f}", "Perplexité test": "{:.2f}"},
                                                 na_rep="-"))
    st.caption("Perplexité par mot sur les 240 phrases de test (plus bas = mieux) : c'est la seule mesure qui s'applique "
               "de la même façon aux modèles avec et sans tags.")

    st.subheader("Tagging : le non supervisé retrouve-t-il les catégories grammaticales ?")
    acc_sup = float(np.mean([p == g for w, gold in test for p, g in zip(sup.viterbi(w), gold)]))
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Supervisé (Viterbi)", f"{acc_sup:.1%}")
    m2.metric(f"Baum-Welch K={K}, many-to-one", f"{tagging_accuracy(bw_model, many, test):.1%}")
    m3.metric("Baum-Welch, one-to-one", f"{tagging_accuracy(bw_model, one, test):.1%}")
    m4.metric("V-measure", f"{v_measure(bw_model, test, tags):.3f}")
    st.caption("many-to-one : chaque état prend son tag majoritaire (croît avec K, trivial si K est grand). one-to-one : au "
               "plus un état par tag (plus strict). Le mapping est calculé avec les tags du train, uniquement pour évaluer.")

    g1, g2 = st.columns(2)
    fig, ax = plt.subplots(figsize=(5, 3.4))
    ax.plot(range(1, len(hist) + 1), hist, color="#c0392b")
    ax.set_xlabel("itération EM"); ax.set_ylabel("log-vraisemblance (train)"); ax.set_title("Baum-Welch : la vraisemblance monte")
    fig.tight_layout(); g1.pyplot(fig)
    C = _confusion(bw_model, train, tags)
    C = C / C.sum(1, keepdims=True).clip(1)
    order = np.argsort([int(np.argmax(r)) for r in C])
    fig, ax = plt.subplots(figsize=(5, 3.4))
    ax.imshow(C[order], cmap="Greys", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(tags))); ax.set_xticklabels(tags, rotation=45, ha="right", fontsize=7)
    ax.set_yticks(range(bw_model.K)); ax.set_yticklabels([f"s{s}" for s in order], fontsize=6)
    ax.set_title("Quel tag derrière chaque état ?", fontsize=9)
    fig.tight_layout(); g2.pyplot(fig)
    st.caption(f"Log-vraisemblance finale des {restarts} redémarrages : "
               + ", ".join(f"{v:,.0f}" for v in sorted(lls, reverse=True))
               + ". Des valeurs différentes = optima locaux différents : EM dépend de l'initialisation.")

    if os.path.exists("results/compare.json"):
        res = json.load(open("results/compare.json"))
        st.subheader("Courbes précalculées (500 phrases par réglage, graine 42)")
        temps = ["0.5", "1.0", "1.5", "2.5"]
        fig, ax = plt.subplots(figsize=(7, 3.4))
        for name, label, col in (("sup", "supervisé (6 états)", "#9a9a9a"), ("sup_split", "supervisé role-split", "#444444"),
                                 ("bw6", "Baum-Welch K=6", "#e07b39"), ("bw12", "Baum-Welch K=12", "#c0392b"),
                                 ("ngram", "trigramme", "#2c7fb8")):
            ax.plot(temps, [res["generation"][name][t]["valid_tag_pattern"] for t in temps], marker="o", label=label, color=col)
        ax.set_xlabel("température"); ax.set_ylabel("structure valide"); ax.set_ylim(0, 1.05); ax.legend(fontsize=7)
        fig.tight_layout(); st.pyplot(fig)
    if os.path.exists("results/compare_real.json"):
        real = json.load(open("results/compare_real.json"))
        st.subheader("Sur du texte réel (Universal Dependencies English EWT, 17 tags)")
        rr = [{"Modèle": "HMM supervisé + Viterbi", "Accuracy": real["supervised_accuracy"], "V-measure": None}]
        for k_, v in real["bw"].items():
            rr.append({"Modèle": f"Baum-Welch K={k_} (many-to-one)", "Accuracy": v["many_to_one"], "V-measure": v["v_measure"]})
            rr.append({"Modèle": f"Baum-Welch K={k_} (one-to-one)", "Accuracy": v["one_to_one"], "V-measure": v["v_measure"]})
        st.dataframe(pd.DataFrame(rr).style.format({"Accuracy": "{:.1%}", "V-measure": "{:.3f}"}, na_rep="-"))
