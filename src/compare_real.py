"""Lab 03 - extension, partie texte REEL : HMM supervise vs Baum-Welch sur Universal Dependencies English EWT.

Lancer :  python -m src.compare_real      (telecharge EWT au premier lancement, ecrit results/compare_real.json)

Supervise : comptages sur 12 544 phrases etiquetees (17 tags UPOS).
Non supervise : Baum-Welch sur le TEXTE SEUL des memes phrases (phrases de <= 40 mots pour borner la memoire),
                K etats anonymes ; evaluation avec un mapping etat -> tag calcule sur le train.
"""
import json
import os
import time

from src.baum_welch import baum_welch, map_states, tagging_accuracy, v_measure
from src.evaluate_real import DIR, FILES, download, load_conllu
from src.pipeline import HMM

MAX_LEN = 40
K_LIST = [17, 30]
N_ITER = 25


def main():
    download()
    train, test = (load_conllu(os.path.join(DIR, FILES[k])) for k in ("train", "test"))
    tags = sorted({t for _, ts in train for t in ts})
    print(f"train: {len(train)} phrases, test: {len(test)} phrases, {len(tags)} tags UPOS")

    sup = HMM(train)
    acc_sup = sum(p == g for w, gold in test for p, g in zip(sup.viterbi(w), gold)) / sum(len(w) for w, _ in test)
    print(f"HMM supervise + Viterbi : {acc_sup:.1%}  (tags vus a l'entrainement)\n")

    short = [(w, t) for w, t in train if len(w) <= MAX_LEN]
    texts = [w for w, _ in short]
    print(f"Baum-Welch : {len(texts)} phrases de <= {MAX_LEN} mots, texte seul, {N_ITER} iterations")
    res = {"supervised_accuracy": acc_sup, "n_train": len(train), "n_test": len(test), "n_tags": len(tags),
           "bw": {}}
    test_text = [w for w, _ in test]
    for K in K_LIST:
        t0 = time.time()
        m, hist = baum_welch(texts, K=K, n_iter=N_ITER, seed=0, verbose=False)
        many, one = map_states(m, short, tags)
        r = {"many_to_one": tagging_accuracy(m, many, test), "one_to_one": tagging_accuracy(m, one, test),
             "v_measure": v_measure(m, test, tags), "perplexity_test": m.perplexity(test_text),
             "loglik_first": hist[0], "loglik_last": hist[-1], "seconds": round(time.time() - t0, 1)}
        res["bw"][str(K)] = r
        print(f"K={K:<3} many-to-one {r['many_to_one']:.1%} | one-to-one {r['one_to_one']:.1%} | "
              f"V-measure {r['v_measure']:.3f} | perplexite test {r['perplexity_test']:.0f} | {r['seconds']}s")
    os.makedirs("results", exist_ok=True)
    json.dump(res, open("results/compare_real.json", "w"), indent=2)
    print("\nEcrit : results/compare_real.json")


if __name__ == "__main__":
    main()
