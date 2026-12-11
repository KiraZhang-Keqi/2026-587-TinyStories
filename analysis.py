"""Bootstrap analysis of the TinyStories judge scores.

Inputs (all real project data):
  key_main.json  : blind id -> run, prompt_id, sample_id  (m1, m5, m20, m90; 200 stories)
  claude.csv     : Claude blind scores for the 200 stories
  human.csv      : human blind scores for the same 200 stories
  key_wd.json    : blind id -> run for the wide/deep round (100 stories)
  claude_wd.csv  : Claude blind scores for the wide/deep round
  blind.jsonl    : the completions (for length)
Writes results.json and figures.
"""
import csv, json, math
import numpy as np
from scipy import stats

B = 10_000
SEED = 20261208
DIMS = ["grammar", "consistency", "creativity", "coherent"]
MAIN = ["m1", "m5", "m20", "m90"]
P = 10  # prompts
S = 5   # samples per prompt


def load(sheet, keyf):
    key = json.load(open(keyf))
    out = {}
    for r in csv.DictReader(open(sheet)):
        k = key[r["id"]]
        out[(k["run"], k["prompt_id"], k["sample_id"])] = dict(
            id=r["id"], grammar=float(r["grammar"]), consistency=float(r["consistency"]),
            creativity=float(r["creativity"]), coherent=float(r["coherent (1/0)"]))
    return out


def tensor(d, runs):
    """array [run, dim, prompt, sample]"""
    a = np.zeros((len(runs), len(DIMS), P, S))
    for i, run in enumerate(runs):
        for p in range(P):
            for s in range(S):
                for j, dim in enumerate(DIMS):
                    a[i, j, p, s] = d[(run, p, s)][dim]
    return a


rng = np.random.default_rng(SEED)
IID = rng.integers(0, P * S, size=(B, P * S))        # resample stories
CLU = rng.integers(0, P, size=(B, P))                 # resample prompts
CLU2 = rng.integers(0, S, size=(B, P, S))             # two-stage: then samples within prompt


def boot_iid(x):          # x: [P,S] -> B means
    f = x.reshape(-1)
    return f[IID].mean(1)


def boot_cluster(x):      # resample prompts, keep all 5 samples
    return x[CLU].mean((1, 2))


def boot_two_stage(x):    # resample prompts, then samples within each chosen prompt
    xs = x[CLU]                                          # B,P,S
    return np.take_along_axis(xs, CLU2, axis=2).mean((1, 2))


def pct(b, a=0.05):
    return [float(np.quantile(b, a / 2)), float(np.quantile(b, 1 - a / 2))]


def bca(x):
    r = stats.bootstrap((x.reshape(-1),), np.mean, n_resamples=B, method="BCa",
                        random_state=np.random.default_rng(SEED))
    return [float(r.confidence_interval.low), float(r.confidence_interval.high)]


def icc1(x):
    """one-way ANOVA ICC(1) with prompts as groups"""
    k = x.shape[1]
    gm = x.mean()
    msb = k * ((x.mean(1) - gm) ** 2).sum() / (x.shape[0] - 1)
    msw = ((x - x.mean(1, keepdims=True)) ** 2).sum() / (x.shape[0] * (k - 1))
    return float((msb - msw) / (msb + (k - 1) * msw)) if (msb + (k - 1) * msw) > 0 else float("nan")


res = {"B": B, "seed": SEED}
claude = load("claude.csv", "key_main.json")
human = load("human.csv", "key_main.json")
C = tensor(claude, MAIN)
H = tensor(human, MAIN)

# ---------------- A. per-model means with four interval methods
for name, A in [("claude", C), ("human", H)]:
    res[f"means_{name}"] = {}
    for i, run in enumerate(MAIN):
        res[f"means_{name}"][run] = {}
        for j, dim in enumerate(DIMS):
            x = A[i, j]
            bi, bc, b2 = boot_iid(x), boot_cluster(x), boot_two_stage(x)
            n = x.size
            se_t = x.std(ddof=1) / math.sqrt(n)
            t = stats.t.ppf(0.975, n - 1)
            entry = dict(mean=float(x.mean()), sd=float(x.std(ddof=1)),
                         t=[float(x.mean() - t * se_t), float(x.mean() + t * se_t)],
                         iid=pct(bi), bca=bca(x), cluster=pct(bc), two_stage=pct(b2),
                         se_iid=float(bi.std()), se_cluster=float(bc.std()),
                         deff=float((bc.std() / bi.std()) ** 2) if bi.std() > 0 else float("nan"),
                         icc=icc1(x))
            if dim == "coherent":
                lo, hi = stats.binomtest(int(x.sum()), n).proportion_ci(method="wilson")
                entry["wilson"] = [float(lo), float(hi)]
            res[f"means_{name}"][run][dim] = entry

# ---------------- B. paired differences between models (same prompt, same sample index)
pairs = [("m5", "m1"), ("m20", "m5"), ("m90", "m20"), ("m20", "m1"), ("m90", "m5")]
for name, A in [("claude", C), ("human", H)]:
    res[f"diff_{name}"] = {}
    for a, b in pairs:
        ia, ib = MAIN.index(a), MAIN.index(b)
        res[f"diff_{name}"][f"{a}-{b}"] = {}
        for j, dim in enumerate(DIMS):
            d = A[ia, j] - A[ib, j]                      # P,S paired differences
            bc = boot_cluster(d)
            # paired percentile CI under resampling prompts; one-sided bootstrap p for H0: delta<=0 (or >=0)
            p_two = 2 * min((bc <= 0).mean(), (bc >= 0).mean())
            # unpaired cluster bootstrap for comparison (independent resampling of prompts per model)
            CLU_b = np.random.default_rng(SEED + 1).integers(0, P, size=(B, P))
            un = A[ia, j][CLU].mean((1, 2)) - A[ib, j][CLU_b].mean((1, 2))
            # sign-flip permutation test on prompt-level mean differences (exact, 2^10)
            pm = d.mean(1)
            signs = np.array([[1 if (m >> k) & 1 else -1 for k in range(P)] for m in range(2 ** P)])
            perm = (signs * pm).mean(1)
            p_perm = float((np.abs(perm) >= abs(pm.mean()) - 1e-12).mean())
            res[f"diff_{name}"][f"{a}-{b}"][dim] = dict(
                delta=float(d.mean()), paired_cluster=pct(bc), unpaired_cluster=pct(un),
                p_boot=float(min(1.0, p_two)), p_signflip=p_perm,
                corr=float(np.corrcoef(A[ia, j].ravel(), A[ib, j].ravel())[0, 1]))

# ---------------- C. "smallest coherent size" and "best model" as bootstrap distributions
for name, A in [("claude", C), ("human", H)]:
    coh = A[:, 3]                                       # run,P,S
    rates = coh[:, CLU].mean((2, 3)).T                  # B,run
    first = []
    for r in rates:
        idx = np.where(r >= 0.5)[0]
        first.append(MAIN[idx[0]] if len(idx) else "none")
    first = np.array(first)
    cons = A[:, 1][:, CLU].mean((2, 3)).T
    best = np.array(MAIN)[cons.argmax(1)]
    res[f"threshold_{name}"] = {
        "smallest_rate_ge_0.5": {m: float((first == m).mean()) for m in MAIN + ["none"]},
        "argmax_consistency": {m: float((best == m).mean()) for m in MAIN},
        "argmax_coherent": {m: float((np.array(MAIN)[rates.argmax(1)] == m).mean()) for m in MAIN},
    }
    res[f"rates_boot_{name}"] = rates  # for figure (removed before dumping)

# ---------------- D. human vs Claude agreement (stories are the unit; cluster bootstrap over prompts)
def flat(A):
    return A.transpose(1, 0, 2, 3).reshape(len(DIMS), -1)   # dim, run*P*S (run-major)


Cf, Hf = flat(C), flat(H)
prompt_of = np.tile(np.repeat(np.arange(P), S), len(MAIN))
idx_by_prompt = [np.where(prompt_of == p)[0] for p in range(P)]


def kappa(a, b):
    po = (a == b).mean()
    pe = a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())
    return (po - pe) / (1 - pe) if pe < 1 else float("nan")


agree = {}
for j, dim in enumerate(DIMS):
    a, b = Cf[j], Hf[j]
    if dim == "coherent":
        stat = lambda x, y: kappa(x, y)
        name = "kappa"
    else:
        stat = lambda x, y: stats.spearmanr(x, y).statistic
        name = "spearman"
    point = float(stat(a, b))
    bs = []
    for bi in range(2000):
        ii = np.concatenate([idx_by_prompt[p] for p in CLU[bi]])
        bs.append(stat(a[ii], b[ii]))
    bs = np.array(bs)
    md = b - a
    bmd = np.array([md[np.concatenate([idx_by_prompt[p] for p in CLU[bi]])].mean() for bi in range(2000)])
    agree[dim] = dict(stat=name, point=point, ci=pct(bs[~np.isnan(bs)]),
                      human_minus_claude=float(md.mean()), hmc_ci=pct(bmd),
                      exact_agree=float((a == b).mean()))
res["agreement"] = agree

# model-level rank agreement
res["model_ranking"] = {
    dim: {"claude": [float(C[i, j].mean()) for i in range(4)],
          "human": [float(H[i, j].mean()) for i in range(4)]} for j, dim in enumerate(DIMS)}

# ---------------- E. wide vs deep (separate Claude round)
wd = load("claude_wd.csv", "key_wd.json")
W = tensor(wd, ["m20_wide", "m20_deep"])
res["wd"] = {}
for i, run in enumerate(["m20_wide", "m20_deep"]):
    res["wd"][run] = {dim: dict(mean=float(W[i, j].mean()), iid=pct(boot_iid(W[i, j])),
                                cluster=pct(boot_cluster(W[i, j]))) for j, dim in enumerate(DIMS)}
res["wd"]["wide-deep"] = {}
for j, dim in enumerate(DIMS):
    d = W[0, j] - W[1, j]
    bc = boot_cluster(d)
    res["wd"]["wide-deep"][dim] = dict(delta=float(d.mean()), paired_cluster=pct(bc),
                                       p_boot=float(min(1, 2 * min((bc <= 0).mean(), (bc >= 0).mean()))))

# ---------------- F. length bias of the judges
blind = {json.loads(l)["id"]: json.loads(l) for l in open("blind.jsonl")}
key = json.load(open("key_main.json"))
words = np.zeros((4, P, S))
for sid, k in key.items():
    words[MAIN.index(k["run"]), k["prompt_id"], k["sample_id"]] = len(blind[sid]["completion"].split())
wf = words.reshape(-1)
res["length"] = {"mean_words": {m: float(words[i].mean()) for i, m in enumerate(MAIN)}}
for name, A in [("claude", C), ("human", H)]:
    res["length"][name] = {}
    for j, dim in enumerate(DIMS):
        y = A[:, j].reshape(-1)
        point = stats.spearmanr(wf, y).statistic
        bs = []
        for bi in range(2000):
            ii = np.concatenate([idx_by_prompt[p] for p in CLU[bi]])
            bs.append(stats.spearmanr(wf[ii], y[ii]).statistic)
        res["length"][name][dim] = dict(rho=float(point), ci=pct(np.array(bs)))

# ---------------- G. bpb: what a bootstrap over val stories would need (analytic bound)
# val split: 27,630 stories, 5,578,132 tokens, 22,104,748 bytes (meta.json)
res["val"] = dict(stories=27630, tokens=5578132, bytes=22104748)

rates_c = res.pop("rates_boot_claude"); rates_h = res.pop("rates_boot_human")
json.dump(res, open("results.json", "w"), indent=1)
np.save("rates_c.npy", rates_c); np.save("rates_h.npy", rates_h)
np.save("C.npy", C); np.save("H.npy", H); np.save("W.npy", W)
print("ok")
