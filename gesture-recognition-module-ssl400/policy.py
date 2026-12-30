"""Accept / verify / unknown decision for one recognised sign (the framework's routing policy).

For each finished sign the classifier gives logits (one score per known sign) and an embedding
(the 512 numbers just before the last layer). Two numbers are computed from them:

  confidence     highest class probability after temperature scaling (calibrated probability)
  unknown score  how familiar the clip looks to the model; higher = more like the known signs

and the sign is routed:

  unknown  unknown score below its threshold -> never auto-accepted; the user picks a word from
           the candidate list or teaches it as a new sign
  verify   the second model (ST-GCN "veto", policy v2) names a different sign, or
           confidence < accept threshold           -> the user picks from the candidate list
  accept   otherwise                               -> the word is used without asking

Candidate list ("chips") shown when the user is asked:
  policy v1        the 5 most probable signs
  policy v2        a conformal prediction set: every sign whose probability is high enough that
                   the true sign is in the set for >= 1 - alpha of signs (split conformal, LAC score;
                   "clustered" = one threshold per group of similar signs, Ding et al. 2023), shown
                   with at least MIN_CHIPS and at most max_chips entries.

All thresholds come from calibration on held-out data (calibrate_policy.py for v1; the Colab
framework notebook, framework.build_app_policy, for v2). Without a policy file the app falls back
to the old rule (raw softmax, "not sure" below 50 %, no unknown check).
"""
import json
import os

import numpy as np

UNKNOWN_METHODS = ("softmax", "energy", "centre", "knn")
KNN_K = 5
MIN_CHIPS = 2


def softmax(z):
    z = z - z.max(-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(-1, keepdims=True)


def logsumexp(z):
    m = z.max(-1, keepdims=True)
    return (m + np.log(np.exp(z - m).sum(-1, keepdims=True)))[..., 0]


def unit(x):
    return x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-12)


def unknown_scores(logits, emb, temperature, centres, bank=None, k=KNN_K):
    """Familiarity scores (higher = more like a known sign) for N clips.

    softmax  max probability after temperature scaling
    energy   T * logsumexp(logits / T)                       (Liu et al., 2020)
    centre   cosine similarity to the nearest sign centre in embedding space
    knn      cosine similarity to the k-th nearest training clip (Sun et al., 2022)
    logits (N, C), emb (N, D), centres (C, D), bank (M, D) training-clip embeddings."""
    logits, emb = np.atleast_2d(logits), np.atleast_2d(emb)
    z = logits / temperature
    out = {"softmax": softmax(z).max(1), "energy": temperature * logsumexp(z)}
    e = unit(emb)
    out["centre"] = (e @ unit(centres).T).max(1)
    if bank is not None and len(bank) >= k:
        out["knn"] = np.sort(e @ unit(bank).T, 1)[:, -k]
    return out


def class_centres(emb, y, n_classes):
    """Mean of the unit-length embeddings of each sign's training clips."""
    e = unit(emb)
    return np.stack([unit(e[y == c].mean(0)) for c in range(n_classes)])


def fit_temperature(logits, y):
    """Temperature that minimises the negative log-likelihood (Guo et al., 2017)."""
    from scipy.optimize import minimize_scalar

    def nll(log_t):
        z = logits / np.exp(log_t)
        return float(-(z[np.arange(len(y)), y] - logsumexp(z)).mean())

    return float(np.exp(minimize_scalar(nll, bounds=(-3, 3), method="bounded").x))


def accept_threshold(conf, correct, target_risk=0.05, delta=0.10):
    """Lowest confidence threshold whose auto-accepted clips have an error rate below target_risk
    with (1 - delta) confidence (one-sided Clopper-Pearson upper bound). Returns >1 if impossible."""
    from scipy.stats import beta
    if len(conf) == 0:
        return 1.01
    o = np.argsort(-conf, kind="stable")
    c, err = conf[o], np.cumsum(~correct[o])
    n = np.arange(1, len(c) + 1)
    upper = np.where(err >= n, 1.0, beta.ppf(1 - delta, err + 1, np.maximum(n - err, 1)))
    ok = np.where(upper <= target_risk)[0]
    return float(c[ok.max()]) if len(ok) else 1.01


# ------------------------------------------------------------------ conformal candidate sets
def conformal_quantile(scores, alpha):
    """Split-conformal threshold: the ceil((n+1)(1-alpha))-th smallest score. With n exchangeable
    calibration scores, a new clip's score is <= it with probability >= 1 - alpha.
    Returns inf (= every sign in the set) when n is too small for that guarantee."""
    scores = np.sort(np.asarray(scores, np.float64))
    n = len(scores)
    r = int(np.ceil((n + 1) * (1 - alpha)))
    return float(scores[r - 1]) if 1 <= r <= n else float("inf")


def lac_scores(P, y):
    """Non-conformity score of the true sign: 1 - its calibrated probability (LAC, Sadinle et al. 2019)."""
    return 1.0 - P[np.arange(len(y)), y]


def fit_conformal(P, y, alpha, n_classes, method="clustered", frac_cluster=0.3, n_clusters=4,
                  min_cluster_clips=5, seed=0):
    """Per-sign threshold qhat[c] on the LAC score; the set of a clip = {c : 1 - p_c <= qhat[c]}.

    marginal   one threshold for all signs (coverage >= 1 - alpha on average over signs)
    classwise  one threshold per sign (needs >= 1/alpha - 1 clips per sign, else every sign)
    clustered  Ding et al. (2023): a fraction frac_cluster of each sign's calibration clips
               describes the sign by quantiles of its scores; k-means groups signs that are equally
               hard; one threshold per group from the remaining clips. Signs with fewer than
               min_cluster_clips clustering clips use the marginal threshold ("null cluster").
    Returns {"method", "alpha", "qhat": (C,), "cluster": (C,) or None, "q_marginal"}."""
    P, y = np.asarray(P, np.float64), np.asarray(y)
    s = lac_scores(P, y)
    q_marg = conformal_quantile(s, alpha)
    out = {"method": method, "alpha": float(alpha), "q_marginal": q_marg, "cluster": None}
    if method == "marginal":
        out["qhat"] = np.full(n_classes, q_marg)
        return out
    if method == "classwise":
        out["qhat"] = np.array([conformal_quantile(s[y == c], alpha) for c in range(n_classes)])
        return out
    if method != "clustered":
        raise ValueError(method)
    from sklearn.cluster import KMeans
    rng = np.random.default_rng(seed)
    is_clu = np.zeros(len(y), bool)
    for c in range(n_classes):
        idx = np.where(y == c)[0]
        is_clu[rng.permutation(idx)[:int(round(frac_cluster * len(idx)))]] = True
    levels = [0.5, 0.6, 0.7, 0.8, 0.9]
    feats, eligible = [], []
    for c in range(n_classes):
        sc = s[is_clu & (y == c)]
        if len(sc) >= min_cluster_clips:
            feats.append(np.quantile(sc, levels)); eligible.append(c)
    cluster = np.full(n_classes, -1)
    k = min(n_clusters, len(eligible))
    if k >= 2:
        cnt = np.array([(is_clu & (y == c)).sum() for c in eligible], float)
        km = KMeans(k, n_init=10, random_state=seed).fit(np.array(feats), sample_weight=cnt)
        cluster[eligible] = km.labels_
    proper = ~is_clu
    q_null = conformal_quantile(s[proper], alpha)
    qhat = np.full(n_classes, q_null)
    q_clu = []
    for j in range(k if k >= 2 else 0):
        members = np.where(cluster == j)[0]
        qj = conformal_quantile(s[proper & np.isin(y, members)], alpha)
        if not np.isfinite(qj):                 # too few clips in the group for the guarantee
            qj = q_null
        qhat[members] = qj; q_clu.append(qj)
    out.update(qhat=qhat, cluster=cluster, q_null=q_null, q_cluster=q_clu)
    return out


def conformal_sets(P, qhat):
    """Boolean (N, C) membership: sign c is in the set if 1 - p_c <= qhat[c]."""
    return (1.0 - np.atleast_2d(P)) <= np.asarray(qhat)[None, :] + 1e-12


def chips(p, in_set, min_chips=MIN_CHIPS, max_chips=5):
    """Sign indices to show: the conformal set in order of probability, at least min_chips,
    at most max_chips."""
    order = np.argsort(-p)
    n = int(np.clip(in_set.sum(), min_chips, max_chips))
    members = [i for i in order if in_set[i]][:n]
    return members + [i for i in order if i not in members][:n - len(members)]


# ------------------------------------------------------------------ policy
class Policy:
    """Routes one sign. Built from policy.json (+ policy_data.npz) or the fallback rule."""

    def __init__(self, classes, cfg=None, centres=None, bank=None):
        self.classes, self.cfg, self.centres, self.bank = list(classes), cfg, centres, bank
        self.calibrated = cfg is not None
        ch = (cfg or {}).get("chips")
        self.qhat = np.asarray(ch["qhat"], np.float64) if ch else None

    @property
    def veto(self):
        """{"model_file", "model_sha1", ...} of the second model, or None (policy v1 / no veto)."""
        return (self.cfg or {}).get("veto")

    @classmethod
    def fallback(cls, classes):
        return cls(classes)

    @classmethod
    def load(cls, path, classes, model_path=None):
        cfg = json.load(open(path, encoding="utf-8"))
        if model_path and cfg.get("model_sha1"):
            import hashlib
            if hashlib.sha1(open(model_path, "rb").read()).hexdigest() != cfg["model_sha1"]:
                raise SystemExit(f"{path} was calibrated for a different model file than {model_path} "
                                 "(retrained?). Re-calibrate the policy, or delete the policy files.")
        data = np.load(os.path.join(os.path.dirname(os.path.abspath(path)), cfg["data_file"]))
        if list(data["classes"]) != list(classes):
            raise SystemExit(f"{path} was calibrated for a different model (sign list differs). "
                             "Re-calibrate the policy for this model.")
        return cls(classes, cfg, data["centres"], data["bank"] if "bank" in data else None)

    @classmethod
    def for_model(cls, model_path, classes, policy_path=None):
        """policy_path, else policy.json next to the model, else the fallback rule."""
        path = policy_path or os.path.join(os.path.dirname(os.path.abspath(model_path)), "policy.json")
        if os.path.exists(path):
            return cls.load(path, classes, model_path)
        if policy_path:
            raise SystemExit(f"policy file not found: {policy_path}")
        print(f"NOTE: no {path} - using the uncalibrated fallback (no unknown-sign check). "
              "Run calibrate_policy.py to create it.")
        return cls.fallback(classes)

    def decide(self, logits, emb, k=5, veto_top1=None):
        """-> dict(route, top=[(sign, prob)...] = the candidate chips, top5, confidence, unknown_score, ...).
        veto_top1: index of the second model's top sign (policy v2 with a veto), or None."""
        logits = np.asarray(logits, np.float64)
        if not self.calibrated:  # old behaviour: raw softmax, accept at >= 50 %
            p = softmax(logits)
            top = np.argsort(-p)[:k]
            conf = float(p[top[0]])
            pairs = [(self.classes[i], float(p[i])) for i in top]
            return {"route": "accept" if conf >= 0.5 else "verify", "top": pairs, "top5": pairs[:5],
                    "confidence": conf, "unknown_score": None, "calibrated": False, "reason": "fallback rule"}
        c = self.cfg
        temp = c["temperature"]
        p = softmax(logits / temp)
        order = np.argsort(-p)
        conf = float(p[order[0]])
        method = c["unknown"]["method"]
        score = float(unknown_scores(logits, emb, temp, self.centres, self.bank)[method][0])
        veto = None
        if self.veto is not None and veto_top1 is not None:
            veto = {"top1": self.classes[int(veto_top1)], "agree": int(veto_top1) == int(order[0])}
        if score < c["unknown"]["threshold"]:
            route, reason = "unknown", "looks unlike every known sign"
        elif veto is not None and not veto["agree"]:
            route, reason = "verify", f"second model says {veto['top1']}"
        elif conf >= c["accept"]["threshold"]:
            route, reason = "accept", "confident"
        else:
            route, reason = "verify", "not confident"
        if self.qhat is not None:
            ch, in_set = c["chips"], conformal_sets(p, self.qhat)[0]
            idx = chips(p, in_set, ch.get("min_chips", MIN_CHIPS), ch.get("max_chips", k))
            set_size = int(in_set.sum())
        else:
            idx, set_size = list(order[:k]), None
        return {"route": route, "top": [(self.classes[i], float(p[i])) for i in idx],
                "top5": [(self.classes[i], float(p[i])) for i in order[:5]], "confidence": conf,
                "unknown_score": score, "unknown_method": method, "calibrated": True, "reason": reason,
                "accept_threshold": c["accept"]["threshold"], "unknown_threshold": c["unknown"]["threshold"],
                "conformal_set_size": set_size, "veto": veto, "policy_version": c.get("version", 1)}
