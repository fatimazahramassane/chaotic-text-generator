"""Lab 03 - extension: HMM NON SUPERVISE (Baum-Welch) vs HMM SUPERVISE.

Le HMM supervise (src/pipeline.py) apprend ses tables en COMPTANT dans un corpus etiquete (mots + tags).
Ici, le HMM non supervise ne voit QUE le texte (aucun tag) : les etats caches sont anonymes (0, 1, 2 ...)
et l'algorithme EM de Baum-Welch ajuste pi, A, B pour maximiser la vraisemblance du texte.

    E-step : forward-backward  -> gamma_t(i) = P(etat_t = i | phrase), xi_t(i,j) = P(etat_t = i, etat_t+1 = j | phrase)
    M-step : pi, A, B  <-  comptages ATTENDUS (au lieu de comptages observes)

Tout est calcule avec des probabilites mises a l'echelle (scaling) : pas d'underflow, pas de log dans la boucle.
Les phrases sont traitees en lot (padding + masque), donc l'entrainement reste rapide meme sur un vrai corpus.
"""
import math
import random

import numpy as np

from src.pipeline import coarse, refine

UNK = "<unk>"


# ------------------------------------------------------------------ HMM sous forme de matrices
class ArrayHMM:
    """HMM discret : pi (K), A (K x K), B (K x V+1). La derniere colonne de B est le mot inconnu."""

    def __init__(self, pi, A, B, vocab, state_names=None):
        self.pi, self.A, self.B = pi, A, B
        self.vocab = list(vocab)
        self.w2i = {w: i for i, w in enumerate(self.vocab)}
        self.K = len(pi)
        self.unk = len(self.vocab)                       # indice du mot inconnu
        self.state_names = state_names or [str(i) for i in range(self.K)]

    # ---- encodage
    def encode(self, words):
        return np.array([self.w2i.get(w, self.unk) for w in words], dtype=np.int64)

    # ---- vraisemblance (forward, echelle) -> log P(phrase)
    def loglik(self, words):
        o = self.encode(words)
        alpha = self.pi * self.B[:, o[0]]
        c = alpha.sum(); ll = math.log(c); alpha /= c
        for t in range(1, len(o)):
            alpha = (alpha @ self.A) * self.B[:, o[t]]
            c = alpha.sum(); ll += math.log(c); alpha /= c
        return ll

    def perplexity(self, sentences):
        """Perplexite par mot sur des phrases (liste de listes de mots) : exp(-log P / nb de mots)."""
        ll = sum(self.loglik(s) for s in sentences)
        n = sum(len(s) for s in sentences)
        return math.exp(-ll / n)

    # ---- Viterbi (log-espace) -> indices d'etats
    def viterbi_states(self, words):
        o = self.encode(words)
        logA, logB, logpi = np.log(self.A), np.log(self.B), np.log(self.pi)
        delta = logpi + logB[:, o[0]]
        back = []
        for t in range(1, len(o)):
            cand = delta[:, None] + logA                  # cand[i, j] : venir de i vers j
            back.append(cand.argmax(0))
            delta = cand.max(0) + logB[:, o[t]]
        path = [int(delta.argmax())]
        for bp in reversed(back):
            path.append(int(bp[path[-1]]))
        return path[::-1]

    # ---- generation avec temperature (poids p ** (1/T), comme count ** (1/T) dans le HMM supervise)
    @staticmethod
    def _draw(p, T, rng):
        w = np.power(np.maximum(p, 1e-300), 1.0 / T)
        return rng.choices(range(len(p)), weights=w.tolist(), k=1)[0]

    def sample(self, rng, T=1.0, max_len=14, stop_word="."):
        """Echantillonne un etat, puis un mot, puis l'etat suivant... La phrase s'arrete quand le mot
        emis est le point final (information presente dans le TEXTE, pas dans des tags)."""
        s = self._draw(self.pi, T, rng)
        states, words = [], []
        while True:
            e = self.B[s, :self.unk]                       # jamais d'<unk> en generation
            w = self.vocab[self._draw(e / e.sum(), T, rng)]
            states.append(s); words.append(w)
            if w == stop_word or len(words) >= max_len:
                break
            s = self._draw(self.A[s], T, rng)
        return words, states


# ------------------------------------------------------------------ supervise -> matrices (meme modele, forme matricielle)
def supervised_to_array(hmm):
    """Convertit un HMM supervise (comptages + lissage add-k) en ArrayHMM pour calculer sa perplexite."""
    vocab = sorted(hmm.vocab)
    names = list(hmm.tags)
    pi = np.array([hmm.p_start(t) for t in names])
    A = np.array([[hmm.p_trans(a, b) for b in names] for a in names])
    B = np.array([[hmm.p_emit(t, w) for w in vocab] + [hmm.p_emit(t, UNK)] for t in names])
    return ArrayHMM(pi / pi.sum(), A / A.sum(1, keepdims=True), B, vocab, names)


# ------------------------------------------------------------------ Baum-Welch (EM) par lots
def _pad(sentences, w2i, unk, max_len=None):
    L = max(len(s) for s in sentences) if max_len is None else max_len
    O = np.zeros((len(sentences), L), dtype=np.int64)
    M = np.zeros((len(sentences), L), dtype=bool)
    for n, s in enumerate(sentences):
        s = s[:L]
        O[n, :len(s)] = [w2i.get(w, unk) for w in s]
        M[n, :len(s)] = True
    return O, M


def baum_welch(sentences, K=6, n_iter=40, seed=0, smooth=1e-3, tol=1e-4, verbose=False):
    """Entraine un HMM a K etats sur des phrases SANS tags. Retourne (ArrayHMM, historique de log-vraisemblance).

    Initialisation aleatoire (pi, A, B tires au hasard puis normalises) : EM ne trouve qu'un optimum LOCAL,
    donc le resultat depend de la graine -> on fait plusieurs redemarrages dans `train_unsupervised`.
    """
    rng = np.random.default_rng(seed)
    vocab = sorted({w for s in sentences for w in s})
    w2i = {w: i for i, w in enumerate(vocab)}
    V = len(vocab) + 1
    unk = V - 1
    O, M = _pad(sentences, w2i, unk)
    N, L = O.shape

    pi = rng.dirichlet(np.ones(K))
    A = rng.dirichlet(np.ones(K), size=K)
    B = rng.dirichlet(np.ones(V - 1), size=K)
    B = np.hstack([B * (1 - 1e-4), np.full((K, 1), 1e-4)])

    history = []
    for it in range(n_iter):
        # ---------- E-step : forward / backward (echelle par phrase et par instant)
        Bo = B[:, O].transpose(1, 2, 0)                    # (N, L, K) : P(mot_t | etat)
        alpha = np.zeros((N, L, K)); c = np.ones((N, L))
        a = pi[None, :] * Bo[:, 0, :]
        c[:, 0] = a.sum(1); alpha[:, 0] = a / c[:, [0]]
        for t in range(1, L):
            a = (alpha[:, t - 1] @ A) * Bo[:, t, :]
            s = a.sum(1)
            valid = M[:, t]
            c[:, t] = np.where(valid, s, 1.0)
            alpha[:, t] = np.where(valid[:, None], a / np.where(valid, s, 1.0)[:, None], alpha[:, t - 1])
        ll = float(np.log(c[M]).sum())

        beta = np.ones((N, L, K))
        for t in range(L - 2, -1, -1):
            b = (Bo[:, t + 1, :] * beta[:, t + 1]) @ A.T
            valid = M[:, t + 1]
            beta[:, t] = np.where(valid[:, None], b / c[:, [t + 1]], 1.0)

        gamma = alpha * beta                               # (N, L, K), deja normalise
        gamma *= M[:, :, None]

        # ---------- M-step : comptages attendus
        new_pi = gamma[:, 0, :].sum(0)
        xi_sum = np.zeros((K, K))
        for t in range(L - 1):
            valid = M[:, t + 1]
            if not valid.any():
                break
            num = alpha[valid, t][:, :, None] * A[None] * (Bo[valid, t + 1, :] * beta[valid, t + 1])[:, None, :]
            num /= c[valid, t + 1][:, None, None]
            xi_sum += num.sum(0)
        new_B = np.zeros((K, V))
        for k in range(K):
            new_B[k] = np.bincount(O[M], weights=gamma[:, :, k][M], minlength=V)
        new_B[:, unk] = 0.0

        pi = (new_pi + smooth) / (new_pi + smooth).sum()
        A = (xi_sum + smooth) / (xi_sum + smooth).sum(1, keepdims=True)
        B = new_B[:, :unk] + smooth
        B = B / B.sum(1, keepdims=True) * (1 - 1e-4)
        B = np.hstack([B, np.full((K, 1), 1e-4)])

        history.append(ll)
        if verbose:
            print(f"  iter {it + 1:>2}  log-vraisemblance = {ll:,.1f}")
        if it > 0 and abs(history[-1] - history[-2]) < tol * abs(history[-2]):
            break
    return ArrayHMM(pi, A, B, vocab), history


def train_unsupervised(sentences, K=6, n_restarts=5, n_iter=40, seed=0):
    """Plusieurs initialisations aleatoires, on garde la meilleure log-vraisemblance (EM = optimum local)."""
    best, best_hist, all_ll = None, None, []
    for r in range(n_restarts):
        m, h = baum_welch(sentences, K=K, n_iter=n_iter, seed=seed + r)
        all_ll.append(h[-1])
        if best is None or h[-1] > best_hist[-1]:
            best, best_hist = m, h
    return best, best_hist, all_ll


# ------------------------------------------------------------------ evaluation du tagging non supervise
def _confusion(model, tagged, tags):
    from collections import Counter
    C = np.zeros((model.K, len(tags)))
    t2i = {t: i for i, t in enumerate(tags)}
    for words, gold in tagged:
        for s, g in zip(model.viterbi_states(words), gold):
            C[s, t2i[g]] += 1
    return C


def map_states(model, train_tagged, tags):
    """Les etats de Baum-Welch n'ont pas de nom : pour les EVALUER (et seulement pour ca) on leur associe un
    tag avec les tags de reference du train.  many-to-one : chaque etat -> son tag majoritaire.
    one-to-one : affectation hongroise (au plus un etat par tag)."""
    from scipy.optimize import linear_sum_assignment
    C = _confusion(model, train_tagged, tags)
    many = {s: tags[int(C[s].argmax())] for s in range(model.K)}
    r, c = linear_sum_assignment(-C)
    one = {int(s): tags[int(t)] for s, t in zip(r, c)}
    return many, one


def tagging_accuracy(model, mapping, test_tagged, fallback=None):
    ok = n = 0
    for words, gold in test_tagged:
        pred = [mapping.get(s, fallback) for s in model.viterbi_states(words)]
        for g, p in zip(gold, pred):
            n += 1; ok += g == p
    return ok / n


def v_measure(model, tagged, tags):
    """V-measure (moyenne harmonique homogeneite/completude) : mesure sans mapping, entre 0 et 1."""
    C = _confusion(model, tagged, tags)
    n = C.sum()
    pc, pk = C.sum(0) / n, C.sum(1) / n
    def H(p):
        p = p[p > 0]; return -(p * np.log(p)).sum()
    Hc, Hk = H(pc), H(pk)
    P = C / n
    nz = P > 0
    Hc_k = -(P[nz] * np.log((P / pk[:, None].clip(1e-12))[nz])).sum()
    Hk_c = -(P[nz] * np.log((P / pc[None, :].clip(1e-12))[nz])).sum()
    h = 1 - Hc_k / Hc if Hc > 0 else 1
    c = 1 - Hk_c / Hk if Hk > 0 else 1
    return 2 * h * c / (h + c) if h + c > 0 else 0.0
