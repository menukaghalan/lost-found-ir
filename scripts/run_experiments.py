"""
All experiments for the report.  Run from the repo root:  python scripts/run_experiments.py [--quick]

 E1  factorial: 3 tokenizers x stemming x stopwords x 3 ranking models (36 configs)
 E2  main effects + paired randomization tests
 E2b how much of the tokenizer gain is the DATE token (attribute tokenizer with DATE tokens withheld)
 E3  BM25 k1/b sensitivity
 E4  query expansion (RM3) and attribute field boosting
 E5  temporal re-ranking
 E6  learning-to-rank: 5-fold cross-validation (grouped by query), 3 learners, feature-group ablation
     + a two-line hand rule over the same candidates (no training) as a sanity baseline for the LTR numbers
 E7  generalisation: everything re-evaluated on a HELD-OUT collection generated with a different seed
     (the LTR model is trained on the main collection only)
Writes results/*.csv (results_quick/ and figures_quick/ with --quick), results/summary.json, results/examples.md, figures/*.png, models/ranker.txt
"""
import csv, itertools, json, os, sys, time
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
os.chdir(ROOT)

from lfir.engine import Index                                    # noqa: E402
from lfir.metrics import evaluate_query, mean, paired_randomization  # noqa: E402
from lfir.ranker import FEATURES, Matcher                       # noqa: E402
import data_gen                                                  # noqa: E402

QUICK = "--quick" in sys.argv
K, DEPTH = 5, 100
RES, FIG = ("results_quick", "figures_quick") if QUICK else ("results", "figures")   # quick runs never touch committed outputs
for d in (RES, FIG, "models"):
    os.makedirs(d, exist_ok=True)
T0 = time.time()


def load(folder):
    docs = list(csv.DictReader(open(f"{folder}/found_items.csv")))
    qs = list(csv.DictReader(open(f"{folder}/lost_reports.csv")))
    qr = defaultdict(dict)
    for r in csv.DictReader(open(f"{folder}/qrels.csv")):
        qr[r["qid"]][r["docno"]] = int(r["grade"])
    return docs, qs, qr


if not os.path.exists("data/found_items.csv"):
    data_gen.generate("data", seed=42)
if not os.path.exists("data/heldout/found_items.csv"):
    data_gen.generate("data/heldout", seed=7)
docs, queries, qrels = load("data")
h_docs, h_queries, h_qrels = load("data/heldout")
if QUICK:
    queries = queries[:80]
qids = [q["qid"] for q in queries]
qmap = {q["qid"]: q for q in queries}
doc_by_id = {d["docno"]: d for d in docs}

TOKS = ["standard", "char3", "attribute"]
TOK_LABEL = {"standard": "Std", "char3": "Char3", "attribute": "Attr"}
MODELS = ["tf", "tfidf", "bm25"]
MODEL_NAME = {"tf": "TF", "tfidf": "TF-IDF", "bm25": "BM25"}
SHOW = ["P@5", "R@5", "F1@5", "MRR", "NDCG@5", "MAP", "Success@1", "Success@5"]

_idx = {}
def get_index(tok, stem, stop, collection="main"):
    key = (tok, stem, stop, collection)
    if key not in _idx:
        _idx[key] = Index(docs if collection == "main" else h_docs, tok, stop=stop, stem=stem)
    return _idx[key]


def evaluate_runs(ranked_by_q, qr):
    per_q = {q: evaluate_query(r, qr[q], K) for q, r in ranked_by_q.items()}
    return per_q, mean(list(per_q.values()))


def run_text(tok, stem, stop, model, qs=None, qr=None, collection="main", **kw):
    qs, qr = qs or queries, qr or qrels
    idx = get_index(tok, stem, stop, collection)
    runs = {q["qid"]: [d for d, _ in idx.search(q["text"], model, k=DEPTH, query_date=q["date"], **kw)] for q in qs}
    return evaluate_runs(runs, qr)


def label(tok, stem, stop, model):
    return f"{TOK_LABEL[tok]}|{'Stem' if stem else 'NoStem'}|{'Stop' if stop else 'NoStop'}|{MODEL_NAME[model]}"


def write_csv(name, rows):
    with open(f"{RES}/{name}.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def r4(m):
    return {k: round(v, 4) for k, v in m.items() if k in SHOW}


# =========================================================== E1 factorial
print("E1 factorial ...", flush=True)
rows, perq = [], {}
for tok, stem, stop, model in itertools.product(TOKS, [False, True], [False, True], MODELS):
    pq, m = run_text(tok, stem, stop, model)
    perq[(tok, stem, stop, model)] = pq
    rows.append(dict(config=label(tok, stem, stop, model), tokenizer=tok, stemming=stem, stopwords=stop,
                     model=MODEL_NAME[model], **r4(m)))
write_csv("e1_all_configs", rows)
best = max(rows, key=lambda r: r["NDCG@5"])
bkey = (best["tokenizer"], best["stemming"], best["stopwords"], {v: k for k, v in MODEL_NAME.items()}[best["model"]])
base_key = ("standard", False, False, "tfidf")
baseline = next(r for r in rows if r["config"] == label(*base_key))

# =========================================================== E2 main effects + significance
factors = {"tokenizer": TOKS, "stemming": [False, True], "stopwords": [False, True], "model": ["TF", "TF-IDF", "BM25"]}
eff = []
for f, levels in factors.items():
    for lv in levels:
        sub = [r for r in rows if r[f] == lv]
        eff.append(dict(factor=f, level=str(lv), n_configs=len(sub), **{m: round(np.mean([r[m] for r in sub]), 4)
                                                                         for m in SHOW}))
write_csv("e2_main_effects", eff)

sig = []
def compare(name, a_pq, b_pq, a_lab, b_lab, ids=None):
    ids = ids or qids
    for metric in ("NDCG@5", "MRR", "Success@5"):
        a = [a_pq[q][metric] for q in ids]
        b = [b_pq[q][metric] for q in ids]
        sig.append(dict(comparison=name, A=a_lab, B=b_lab, metric=metric, mean_A=round(np.mean(a), 4),
                        mean_B=round(np.mean(b), 4), diff=round(np.mean(a) - np.mean(b), 4),
                        p_value=round(paired_randomization(a, b, trials=5000), 4)))
tok, stem, stop, model = bkey
for other in TOKS:
    if other != tok:
        compare(f"tokenizer vs {other}", perq[bkey], perq[(other, stem, stop, model)], label(*bkey),
                label(other, stem, stop, model))
compare("stemming", perq[bkey], perq[(tok, not stem, stop, model)], label(*bkey), label(tok, not stem, stop, model))
compare("stopwords", perq[bkey], perq[(tok, stem, not stop, model)], label(*bkey), label(tok, stem, not stop, model))
for other in MODELS:
    if other != model:
        compare(f"model vs {MODEL_NAME[other]}", perq[bkey], perq[(tok, stem, stop, other)], label(*bkey),
                label(tok, stem, stop, other))

# =========================================================== E2b date-token ablation
# Lost reports and found items both mention a date, and the attribute tokenizer turns it into one DATE_yyyymmdd
# token, so part of its gain is exact same-day matching rather than vocabulary.  Withhold the token to split the two.
print("E2b date-token ablation ...", flush=True)
nd_pq, nd_m = run_text("attribute_nodate", stem, stop, model)
std_key, attr_key = ("standard", stem, stop, model), ("attribute", stem, stop, model)
tail = label("standard", stem, stop, model).split("|", 1)[1]
write_csv("e2b_date_token_ablation", [
    dict(system=f"Standard tokenizer ({tail})", **r4(mean(list(perq[std_key].values())))),
    dict(system="Attribute-aware, DATE tokens withheld (vocabulary only)", **r4(nd_m)),
    dict(system="Attribute-aware, full (vocabulary + DATE token)", **r4(mean(list(perq[attr_key].values()))))])
compare("vocabulary only (no DATE token) vs standard", nd_pq, perq[std_key], "Attr no DATE", label(*std_key))
compare("DATE token", perq[attr_key], nd_pq, label(*attr_key), "Attr no DATE")

# =========================================================== E3 BM25 sweep
print("E3 bm25 sweep ...", flush=True)
k1s, bs = [0.5, 0.9, 1.2, 1.6, 2.0], [0.0, 0.25, 0.5, 0.75, 1.0]
sweep = []
for k1 in k1s:
    for b in bs:
        _, m = run_text(tok, stem, stop, "bm25", k1=k1, b=b)
        sweep.append(dict(k1=k1, b=b, NDCG5=round(m["NDCG@5"], 4), MRR=round(m["MRR"], 4)))
write_csv("e3_bm25_sweep", sweep)

# =========================================================== E4 RM3 + field boost, E5 temporal
print("E4/E5 query expansion + temporal ...", flush=True)
qx = []
variants = [("BM25 (best text pipeline)", {}),
            ("+ RM3 (5 docs, 10 terms, alpha=0.3)", dict(rm3=True)),
            ("+ RM3 (3 docs, 5 terms, alpha=0.2)", dict(rm3=True, rm3_args=dict(fb_docs=3, fb_terms=5, alpha=0.2))),
            ("+ RM3 (10 docs, 20 terms, alpha=0.5)", dict(rm3=True, rm3_args=dict(fb_docs=10, fb_terms=20, alpha=0.5))),
            ("+ TYPE field boost x3", dict(field_boost={"TYPE": 3})),
            ("+ date filter only", dict(temporal=True, lam=0.0)),
            ("+ date filter + recency prior (lambda=3)", dict(temporal=True, lam=3.0))]
for name, kw in variants:
    pq, m = run_text(tok, stem, stop, "bm25", **kw)
    perq[("x", name)] = pq
    qx.append(dict(system=name, **r4(m)))
write_csv("e4_e5_expansion_temporal", qx)
compare("RM3", perq[("x", variants[1][0])], perq[bkey], "RM3", label(*bkey))
compare("date prior", perq[("x", variants[-1][0])], perq[bkey], "BM25+date", label(*bkey))

# =========================================================== E6 learning to rank
print("E6 learning-to-rank ...", flush=True)
import lightgbm as lgb
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

matcher = Matcher(docs)
FEAT = {}
for q in queries:
    pool, X, _ = matcher.featurize(q["text"], q["date"])
    y = np.array([qrels[q["qid"]].get(d, 0) for d in pool])
    FEAT[q["qid"]] = (pool, X, y)

GROUPS = {
    "lexical": [f for f in FEATURES if f.startswith(("bm25", "inv_rank", "tfidf"))],
    "attributes": [f for f in FEATURES if f.split("_")[0] in ("type", "color", "brand", "loc", "q", "n")],
    "date": [f for f in FEATURES if f.startswith("date")],
    "char_ngram": ["bm25_char", "bm25_char_rel", "inv_rank_char"],
}
LGB_COMMON = dict(learning_rate=0.05, num_leaves=15, min_data_in_leaf=20, feature_fraction=0.9, verbose=-1, seed=1)
ROUNDS = 300


def fit(kind, ids, cols):
    X = np.vstack([FEAT[q][1][:, cols] for q in ids])
    y = np.concatenate([FEAT[q][2] for q in ids])
    if kind == "logreg":
        sc = StandardScaler().fit(X)
        clf = LogisticRegression(max_iter=2000, C=1.0).fit(sc.transform(X), (y == 2).astype(int))
        return lambda Z: clf.predict_proba(sc.transform(Z))[:, 1]
    if kind == "lambdamart":
        ds = lgb.Dataset(X, y, group=[len(FEAT[q][2]) for q in ids])
        bst = lgb.train(dict(objective="lambdarank", metric="ndcg", **LGB_COMMON), ds, ROUNDS)
    else:
        ds = lgb.Dataset(X, (y == 2).astype(int))
        bst = lgb.train(dict(objective="binary", **LGB_COMMON), ds, ROUNDS)
    return lambda Z, b=bst: b.predict(Z)


def cv(kind, cols, folds=5, ids=None):
    ids = ids or qids
    rng = np.random.RandomState(0)
    order = rng.permutation(len(ids))
    runs = {}
    for f in range(folds):
        test = [ids[i] for i in order[f::folds]]
        train = [q for q in ids if q not in set(test)]
        pred = fit(kind, train, cols)
        for q in test:
            pool, X, _ = FEAT[q]
            s = pred(X[:, cols]) if len(pool) else []
            imp = X[:, FEATURES.index("date_impossible")] if len(pool) else []
            runs[q] = [pool[j] for j in np.argsort(-np.asarray(s)) if not imp[j]]
    return evaluate_runs(runs, qrels)


ALL = list(range(len(FEATURES)))
ltr_rows = []
for kind, name in [("logreg", "Logistic regression (all features)"), ("lambdamart", "LambdaMART (LightGBM lambdarank)"),
                   ("binary", "LightGBM binary classifier")]:
    pq, m = cv(kind, ALL)
    perq[("ltr", kind)] = pq
    ltr_rows.append(dict(system=name, **r4(m)))
write_csv("e6_ltr", ltr_rows)
abl = [dict(features="all", **r4(mean(list(perq[("ltr", "binary")].values()))))]
for g, fs in GROUPS.items():
    cols = [i for i, f in enumerate(FEATURES) if f not in fs]
    _, m = cv("binary", cols)
    abl.append(dict(features=f"without {g}", **r4(m)))
write_csv("e6_ltr_ablation", abl)

# Sanity baseline: a two-line hand rule over the SAME candidate pool, no training and no lexical score:
# fewest attribute conflicts first, then the smallest date gap.  If this is close to LTR, the model has mostly
# learned the generator's own rules (true matches are always found 0-5 days after the loss).
i_conf, i_dec, i_imp = (FEATURES.index(f) for f in ("n_conflicts", "date_decay", "date_impossible"))
rule_runs = {}
for q in qids:
    pool, X, _ = FEAT[q]
    order = sorted(range(len(pool)), key=lambda j: (X[j, i_conf], -X[j, i_dec]))
    rule_runs[q] = [pool[j] for j in order if not X[j, i_imp]]
perq[("rule",)], rule_m = evaluate_runs(rule_runs, qrels)
rule_rows = [dict(system="Hand rule: fewest attribute conflicts, then closest date (no training)", **r4(rule_m)),
             dict(system="LightGBM binary classifier (5-fold CV)", **r4(mean(list(perq[("ltr", "binary")].values()))))]
write_csv("e6_rule_baseline", rule_rows)

# final model on ALL main-collection queries (for the app + held-out test)
X_all = np.vstack([FEAT[q][1] for q in qids])
y_all = np.concatenate([FEAT[q][2] for q in qids])
final = lgb.train(dict(objective="binary", **LGB_COMMON), lgb.Dataset(X_all, (y_all == 2).astype(int),
                                                                      feature_name=FEATURES), ROUNDS)
if not QUICK:
    final.save_model("models/ranker.txt")
imp = sorted(zip(FEATURES, final.feature_importance("gain")), key=lambda x: -x[1])
write_csv("e6_feature_importance", [dict(feature=f, gain=round(float(g), 1)) for f, g in imp])

# =========================================================== headline + significance vs LTR
compare("LTR vs BM25+date", perq[("ltr", "binary")], perq[("x", variants[-1][0])], "LTR (binary)", "BM25+date")
compare("LTR vs baseline", perq[("ltr", "binary")], perq[base_key], "LTR (binary)", label(*base_key))
compare("LTR vs hand rule", perq[("ltr", "binary")], perq[("rule",)], "LTR (binary)", "Hand rule")
write_csv("e2_significance", sig)

headline = [
    dict(system="Baseline: Std tokenizer, TF-IDF", **r4(mean(list(perq[base_key].values())))),
    dict(system=f"Best text pipeline: {best['config']}", **r4(mean(list(perq[bkey].values())))),
    dict(system="+ date filter + recency prior", **r4(mean(list(perq[("x", variants[-1][0])].values())))),
    dict(system="Learning-to-rank (LightGBM, 5-fold CV)", **r4(mean(list(perq[("ltr", "binary")].values())))),
]
write_csv("headline_main", headline)

# =========================================================== E7 held-out collection
print("E7 held-out collection ...", flush=True)
h_ids = [q["qid"] for q in h_queries]
held = []
_, m = run_text("standard", False, False, "tfidf", h_queries, h_qrels, "heldout")
held.append(dict(system="Baseline: Std tokenizer, TF-IDF", **r4(m)))
_, m = run_text(tok, stem, stop, model, h_queries, h_qrels, "heldout")
held.append(dict(system=f"Best text pipeline: {best['config']}", **r4(m)))
_, m = run_text(tok, stem, stop, "bm25", h_queries, h_qrels, "heldout", temporal=True, lam=3.0)
held.append(dict(system="+ date filter + recency prior", **r4(m)))
hm = Matcher(h_docs)
hm.model = final
runs = {}
for q in h_queries:
    runs[q["qid"]] = [r["docno"] for r in hm.rank(q["text"], q["date"], k=DEPTH)]
_, m = evaluate_runs(runs, h_qrels)
held.append(dict(system="Learning-to-rank (trained on main collection only)", **r4(m)))
write_csv("e7_heldout", held)

# =========================================================== per type + Success@k curve + examples
qtype = {q["qid"]: q["type"] for q in queries}
pt = []
for t in sorted(set(qtype.values())):
    ids = [q for q in qids if qtype[q] == t]
    pt.append(dict(item_type=t, n=len(ids), **{f"{nm}_NDCG5": round(np.mean([perq[k][q]["NDCG@5"] for q in ids]), 3)
                                              for nm, k in [("baseline", base_key), ("ltr", ("ltr", "binary"))]}))
write_csv("per_type", pt)

st = []
for tk, sm, sp in itertools.product(TOKS, [False, True], [False, True]):
    ix = get_index(tk, sm, sp)
    st.append(dict(tokenizer=tk, stemming=sm, stopwords=sp, vocabulary=ix.vocab_size, avg_doc_len=round(ix.avgdl, 1),
                   postings=sum(len(p) for p in ix.postings.values())))
write_csv("index_stats", st)

# examples where LTR fixed a BM25 failure
ex = ["# Worked examples: where learning-to-rank fixed the text pipeline\n"]
gain = sorted(qids, key=lambda q: perq[("ltr", "binary")][q]["MRR"] - perq[bkey][q]["MRR"], reverse=True)[:4]
for q in gain:
    true = [d for d, g in qrels[q].items() if g == 2][0]
    ex.append(f"\n## {q}\n**Lost:** {qmap[q]['text']}\n\n**True match {true}:** {doc_by_id[true]['text']}\n\n"
              f"MRR text pipeline {perq[bkey][q]['MRR']:.2f} -> LTR {perq[('ltr', 'binary')][q]['MRR']:.2f}\n")
open(f"{RES}/examples.md", "w").write("".join(ex))

# =========================================================== figures
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
PAL = {"standard": "#A0AEC0", "char3": "#D69E2E", "attribute": "#2B6CB0"}

fig, ax = plt.subplots(figsize=(11, 7.5))
order = sorted(rows, key=lambda r: r["NDCG@5"])
ax.barh([r["config"] for r in order], [r["NDCG@5"] for r in order], color=[PAL[r["tokenizer"]] for r in order])
for i, r in enumerate(order):
    ax.text(r["NDCG@5"] + 0.004, i, f"{r['NDCG@5']:.3f}", va="center", fontsize=7)
ax.tick_params(axis="y", labelsize=7)
ax.set_xlabel("NDCG@5")
ax.set_title("E1: all 36 configurations  (blue = attribute-aware, gold = char 3-gram, grey = standard)")
fig.tight_layout(); fig.savefig(f"{FIG}/fig1_all_configs.png", dpi=170); plt.close()

fig, axes = plt.subplots(1, 4, figsize=(13, 3.6), sharey=True)
for ax, (f, levels) in zip(axes, factors.items()):
    x = np.arange(4); w = 0.8 / len(levels)
    for j, lv in enumerate(levels):
        r = next(e for e in eff if e["factor"] == f and e["level"] == str(lv))
        ax.bar(x + j * w - 0.4 + w / 2, [r[m] for m in ["P@5", "R@5", "MRR", "NDCG@5"]], w, label=str(lv))
    ax.set_xticks(x); ax.set_xticklabels(["P@5", "R@5", "MRR", "NDCG@5"], fontsize=8)
    ax.set_title(f); ax.legend(fontsize=7, frameon=False)
fig.suptitle("E2: main effect of each design choice (mean over all other factors)")
fig.tight_layout(); fig.savefig(f"{FIG}/fig2_main_effects.png", dpi=170); plt.close()

grid = np.array([[next(s for s in sweep if s["k1"] == a and s["b"] == b)["NDCG5"] for b in bs] for a in k1s])
fig, ax = plt.subplots(figsize=(5.6, 4.2))
im = ax.imshow(grid, cmap="Blues", aspect="auto")
ax.set_xticks(range(len(bs))); ax.set_xticklabels(bs); ax.set_yticks(range(len(k1s))); ax.set_yticklabels(k1s)
ax.set_xlabel("b"); ax.set_ylabel("k1"); ax.set_title("E3: BM25 NDCG@5 sensitivity")
for i in range(len(k1s)):
    for j in range(len(bs)):
        ax.text(j, i, f"{grid[i, j]:.3f}", ha="center", va="center", fontsize=7,
                color="white" if grid[i, j] > grid.mean() else "black")
fig.colorbar(im); fig.tight_layout(); fig.savefig(f"{FIG}/fig3_bm25_sweep.png", dpi=170); plt.close()

fig, ax = plt.subplots(figsize=(9, 4))
names = [h["system"].split(":")[0].replace("Learning-to-rank (LightGBM, 5-fold CV)", "Learning-to-rank")
         for h in headline]
x = np.arange(len(headline))
for j, (met, c) in enumerate([("MRR", "#A0AEC0"), ("NDCG@5", "#2B6CB0"), ("Success@5", "#C05621")]):
    v = [h[met] for h in headline]
    ax.bar(x + (j - 1) * 0.26, v, 0.26, label=met, color=c)
    for xi, vi in zip(x, v):
        ax.text(xi + (j - 1) * 0.26, vi + 0.01, f"{vi:.2f}", ha="center", fontsize=7)
ax.set_xticks(x); ax.set_xticklabels(["Baseline\n(Std, TF-IDF)", "Best text\n(Attr, BM25)", "+ date prior",
                                       "Learning\nto rank"])
ax.set_ylim(0, 1.05); ax.legend(frameon=False, ncol=3); ax.set_title("Headline: each stage of the system")
fig.tight_layout(); fig.savefig(f"{FIG}/fig4_headline.png", dpi=170); plt.close()

fig, ax = plt.subplots(figsize=(6.5, 5))
top = imp[:15][::-1]
ax.barh([f for f, _ in top], [g for _, g in top], color="#2B6CB0")
ax.set_xlabel("total gain"); ax.set_title("E6: what the ranker relies on (LightGBM gain)")
fig.tight_layout(); fig.savefig(f"{FIG}/fig5_feature_importance.png", dpi=170); plt.close()

fig, ax = plt.subplots(figsize=(7, 3.6))
ax.barh([a["features"] for a in abl][::-1], [a["NDCG@5"] for a in abl][::-1],
        color=(["#2B6CB0"] + ["#A0AEC0"] * (len(abl) - 1))[::-1])
for i, a in enumerate(abl[::-1]):
    ax.text(a["NDCG@5"] + 0.005, i, f"{a['NDCG@5']:.3f}", va="center", fontsize=8)
ax.set_xlabel("NDCG@5 (5-fold CV)"); ax.set_title("E6: feature-group ablation"); ax.set_xlim(0, 1)
fig.tight_layout(); fig.savefig(f"{FIG}/fig6_ablation.png", dpi=170); plt.close()

# Success@k curves
def ranks_of(run_fn):
    out = []
    for q in queries:
        true = [d for d, g in qrels[q["qid"]].items() if g == 2][0]
        r = run_fn(q)
        out.append(r.index(true) + 1 if true in r else 999)
    return out
bi, si = get_index(tok, stem, stop), get_index("standard", False, False)
curves = {"Baseline (Std, TF-IDF)": ranks_of(lambda q: [d for d, _ in si.search(q["text"], "tfidf", k=DEPTH)]),
          "Best text + date prior": ranks_of(lambda q: [d for d, _ in bi.search(q["text"], "bm25", k=DEPTH,
                                                                                   query_date=q["date"], temporal=True)])}
cv_runs = {}
rng = np.random.RandomState(0); order_ = rng.permutation(len(qids))
for f in range(5):
    test = [qids[i] for i in order_[f::5]]
    pred = fit("binary", [q for q in qids if q not in set(test)], ALL)
    for q in test:
        pool, X, _ = FEAT[q]
        cv_runs[q] = [pool[j] for j in np.argsort(-pred(X))] if len(pool) else []
curves["Learning-to-rank (CV)"] = ranks_of(lambda q: cv_runs[q["qid"]])
fig, ax = plt.subplots(figsize=(7, 3.8))
ks = list(range(1, 21))
for (nm, rk), c in zip(curves.items(), ["#A0AEC0", "#2B6CB0", "#C05621"]):
    ax.plot(ks, [np.mean([r <= k for r in rk]) for k in ks], marker="o", ms=3, label=nm, color=c)
ax.axvline(5, ls="--", c="gray", lw=0.8); ax.set_xticks([1, 5, 10, 15, 20]); ax.set_ylim(0, 1)
ax.set_xlabel("k (items a staff member checks)"); ax.set_ylabel("Success@k")
ax.legend(frameon=False, fontsize=8); ax.set_title("How many items must be checked to find the owner's item?")
fig.tight_layout(); fig.savefig(f"{FIG}/fig7_success_at_k.png", dpi=170); plt.close()

summary = dict(headline=headline, heldout=held, best_text_config=best["config"], ltr=ltr_rows,
               rule_baseline=rule_rows[0], date_token_ablation=r4(nd_m),
               pool_recall=float(np.mean([any(g == 2 for g in FEAT[q][2]) for q in qids])),
               n_queries=len(qids), n_docs=len(docs), runtime_s=round(time.time() - T0, 1))
json.dump(summary, open(f"{RES}/summary.json", "w"), indent=2)
if not QUICK:
    json.dump(dict(features=FEATURES, trained_on=f"{len(qids)} queries / {len(docs)} found items (seed 42)",
                   objective="binary (P(true match))", rounds=ROUNDS, params=LGB_COMMON,
                   cv_metrics=ltr_rows[2], heldout_metrics=held[-1]), open("models/model_card.json", "w"), indent=2)
print(json.dumps(dict(headline=headline, heldout=held), indent=1))
print(f"done in {time.time() - T0:.0f}s")
