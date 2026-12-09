"""Lab 03 - extension : HMM supervise (corpus avec tags) vs HMM non supervise Baum-Welch (texte seul).

Lancer :  python -m src.compare        (ecrit results/compare.json, results/compare.png, data/corpus_text_only.csv)

Memes donnees, deux vues :
  * vue supervisee      : (mots, tags)  -> comptages -> pi, A, B
  * vue non supervisee  : mots seuls    -> Baum-Welch (EM) -> pi, A, B  (etats anonymes)
Meme decoupage par document (960 train / 240 test), memes metriques de generation, meme graine.
"""
import csv
import json
import os
import random

import numpy as np

from src.baum_welch import (ArrayHMM, map_states, supervised_to_array, tagging_accuracy, train_unsupervised,
                            v_measure, baum_welch)
from src.pipeline import HMM, NGramGenerator, generation_metrics, load_tagged, split_by_document

N = 500
TEMPS = [0.5, 1.0, 1.5, 2.5]
K_LIST = [4, 6, 8, 10, 12, 14, 16]
K_MAIN = (6, 12)            # K = nb de tags (6)  /  K = nb d'etats role-split (12)


def export_text_only(src="data/corpus.csv", dst="data/corpus_text_only.csv"):
    """Vue NON supervisee du corpus : on supprime la colonne des tags."""
    with open(src, encoding="utf-8") as f, open(dst, "w", encoding="utf-8", newline="") as g:
        w = csv.writer(g)
        w.writerow(["doc_id", "sentence"])
        for row in csv.DictReader(f):
            w.writerow([row["doc_id"], row["sentence"]])


def sample_many(model, kind, T, n=N, seed=42):
    rng = random.Random(seed)
    if kind == "sup":
        return [model.sample_sentence(rng, T) for _ in range(n)]
    if kind == "bw":
        return [(model.sample(rng, T)[0], None) for _ in range(n)]
    return [(model.sample_sentence(rng, T), None) for _ in range(n)]


def main():
    export_text_only()
    docs = load_tagged()
    train, test = split_by_document(docs)
    tags = sorted({t for _, ts in train for t in ts})
    train_text, test_text = [w for w, _ in train], [w for w, _ in test]
    print(f"train: {len(train)} phrases | test: {len(test)} phrases | tags de reference : {len(tags)}")
    print("vue non supervisee : le corpus est reduit au texte (data/corpus_text_only.csv)\n")

    # ------------------------------------------------------------ modeles
    sup = HMM(train)
    sup_split = HMM(train, split_states=True)
    ng = NGramGenerator(train_text)
    bw = {}
    for K in K_MAIN:
        model, hist, lls = train_unsupervised(train_text, K=K, n_restarts=5, n_iter=80)
        bw[K] = (model, hist, lls)
        print(f"Baum-Welch K={K:<2}: {len(hist)} iterations, log-vraisemblance train = {hist[-1]:,.1f} "
              f"(5 graines : {min(lls):,.0f} .. {max(lls):,.0f})")

    res = {"K_main": list(K_MAIN)}

    # ------------------------------------------------------------ 1. perplexite sur le test (monnaie commune)
    ppl = {"HMM supervise (6 etats)": supervised_to_array(sup).perplexity(test_text),
           "HMM supervise role-split (12 etats)": supervised_to_array(sup_split).perplexity(test_text)}
    for K in K_MAIN:
        ppl[f"Baum-Welch K={K}"] = bw[K][0].perplexity(test_text)
    res["perplexity_test"] = ppl
    print("\nPerplexite par mot sur le test (plus bas = mieux) :")
    for k, v in ppl.items():
        print(f"  {k:<38}{v:>8.3f}")

    # ------------------------------------------------------------ 2. tagging
    tag_res = {"HMM supervise (Viterbi)": {"accuracy": 1.0}}
    acc_sup = np.mean([p == g for w, gold in test for p, g in zip(sup.viterbi(w), gold)])
    tag_res["HMM supervise (Viterbi)"]["accuracy"] = float(acc_sup)
    print(f"\nTagging sur le test.  supervise : {acc_sup:.1%}  (les tags sont VUS a l'entrainement)")
    print(f"{'K':>4} {'many-to-one':>12} {'one-to-one':>11} {'V-measure':>10}   (mapping etat->tag calcule sur le train)")
    sweep = {}
    for K in K_LIST:
        m, _, _ = train_unsupervised(train_text, K=K, n_restarts=3, n_iter=80)
        many, one = map_states(m, train, tags)
        sweep[K] = {"many_to_one": tagging_accuracy(m, many, test), "one_to_one": tagging_accuracy(m, one, test),
                    "v_measure": v_measure(m, test, tags), "perplexity": m.perplexity(test_text)}
        s = sweep[K]
        print(f"{K:>4} {s['many_to_one']:>12.1%} {s['one_to_one']:>11.1%} {s['v_measure']:>10.3f}")
    res["tagging_sup"] = tag_res
    res["tagging_bw_by_K"] = {str(k): v for k, v in sweep.items()}

    # ------------------------------------------------------------ 3. robustesse aux graines (optimum local)
    seeds = {}
    print("\nRobustesse : 10 entrainements Baum-Welch independants (1 graine chacun)")
    for K in K_MAIN:
        accs, lls = [], []
        for sd in range(10):
            m, h = baum_welch(train_text, K=K, n_iter=80, seed=100 + sd)
            many, _ = map_states(m, train, tags)
            accs.append(tagging_accuracy(m, many, test)); lls.append(h[-1])
        seeds[str(K)] = {"acc_mean": float(np.mean(accs)), "acc_std": float(np.std(accs)),
                         "acc_min": float(min(accs)), "acc_max": float(max(accs)),
                         "ll_min": float(min(lls)), "ll_max": float(max(lls))}
        s = seeds[str(K)]
        print(f"  K={K:<2} many-to-one : {s['acc_mean']:.1%} +- {s['acc_std']:.1%}  (min {s['acc_min']:.1%}, max {s['acc_max']:.1%})")
    res["seeds"] = seeds

    # ------------------------------------------------------------ 4. generation (meme protocole que src/evaluate.py)
    res["generation"] = {name: {} for name in ("sup", "sup_split", "bw6", "bw12", "ngram")}
    print(f"\nGeneration, {N} phrases par reglage.  valid-pattern | sujet-verbe plausible | nouvelles | distinct-2")
    for T in TEMPS:
        sets = {"sup": generation_metrics(sample_many(sup, "sup", T), train, sup),
                "sup_split": generation_metrics(sample_many(sup_split, "sup", T), train, sup),
                "bw6": generation_metrics(sample_many(bw[6][0], "bw", T), train, sup_split),
                "bw12": generation_metrics(sample_many(bw[12][0], "bw", T), train, sup_split),
                "ngram": generation_metrics(sample_many(ng, "ng", T), train, sup_split)}
        for name, m in sets.items():
            res["generation"][name][str(T)] = m
            print(f"  T={T:<3} {name:<10}{m['valid_tag_pattern']:>7.1%}{m['plausible_subject_verb']:>9.1%}"
                  f"{m['novel_sentences']:>9.1%}{m['distinct_2']:>8.3f}")

    # ------------------------------------------------------------ 5. etats decouverts par Baum-Welch K=12
    m12 = bw[12][0]
    many, _ = map_states(m12, train, tags)
    states = []
    for s in range(m12.K):
        top = np.argsort(-m12.B[s, :m12.unk])[:6]
        states.append({"state": s, "tag_majoritaire": many[s], "top_words": [m12.vocab[i] for i in top],
                       "next_states": [int(i) for i in np.argsort(-m12.A[s])[:2]]})
    res["bw12_states"] = states
    res["bw_loglik_curves"] = {str(K): bw[K][1] for K in K_MAIN}

    os.makedirs("results", exist_ok=True)
    json.dump(res, open("results/compare.json", "w"), indent=2)
    plot(res, bw, train, tags)
    print("\nEcrit : results/compare.json, results/compare.png, data/corpus_text_only.csv")


def plot(res, bw, train, tags):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 3, figsize=(13.5, 3.9))
    xs = np.arange(len(TEMPS))
    for i, (key, label, col) in enumerate((("sup", "supervise (6 etats)", "#9a9a9a"), ("sup_split", "supervise role-split (12)", "#444444"),
                                           ("bw6", "Baum-Welch K=6", "#e07b39"), ("bw12", "Baum-Welch K=12", "#c0392b"))):
        ax[0].plot(xs, [res["generation"][key][str(t)]["valid_tag_pattern"] for t in TEMPS], marker="o", label=label, color=col)
    ax[0].set_xticks(xs); ax[0].set_xticklabels([f"T={t}" for t in TEMPS]); ax[0].set_ylim(0, 1.05)
    ax[0].set_ylabel("phrases a structure valide"); ax[0].set_title("Structure des phrases generees"); ax[0].legend(fontsize=7)

    Ks = sorted(int(k) for k in res["tagging_bw_by_K"])
    ax[1].plot(Ks, [res["tagging_bw_by_K"][str(k)]["many_to_one"] for k in Ks], marker="o", color="#c0392b", label="many-to-one")
    ax[1].plot(Ks, [res["tagging_bw_by_K"][str(k)]["one_to_one"] for k in Ks], marker="s", color="#e07b39", label="one-to-one")
    ax[1].axhline(res["tagging_sup"]["HMM supervise (Viterbi)"]["accuracy"], ls="--", color="#444444", label="supervise")
    ax[1].set_xlabel("nombre d'etats K de Baum-Welch"); ax[1].set_ylabel("accuracy de tagging (test)"); ax[1].set_ylim(0, 1.05)
    ax[1].set_title("Tagging sans aucun tag vu"); ax[1].legend(fontsize=7)

    for K, col in zip(K_MAIN, ("#e07b39", "#c0392b")):
        h = res["bw_loglik_curves"][str(K)]
        ax[2].plot(range(1, len(h) + 1), h, color=col, label=f"K={K}")
    ax[2].set_xlabel("iteration EM"); ax[2].set_ylabel("log-vraisemblance (train)"); ax[2].set_title("EM augmente la vraisemblance"); ax[2].legend(fontsize=7)
    fig.tight_layout(); fig.savefig("results/compare.png", dpi=160)

    # etats -> tags (K = 12)
    m12 = bw[12][0]
    from src.baum_welch import _confusion
    C = _confusion(m12, train, tags)
    C = C / C.sum(1, keepdims=True).clip(1)
    order = np.argsort([int(np.argmax(r)) for r in C])
    fig, ax = plt.subplots(figsize=(5.6, 4.4))
    ax.imshow(C[order], cmap="Greys", vmin=0, vmax=1)
    ax.set_xticks(range(len(tags))); ax.set_xticklabels(tags, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(m12.K)); ax.set_yticklabels([f"etat {s}" for s in order], fontsize=7)
    ax.set_title("Baum-Welch K=12 : tag de reference de chaque etat\n(tags jamais vus pendant l'entrainement)", fontsize=9)
    fig.tight_layout(); fig.savefig("results/bw_states.png", dpi=160)


if __name__ == "__main__":
    main()
