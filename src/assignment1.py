# %% [markdown]
# # DLC Assignment 1 — Leakage-free intrusion detection on CIC-IDS2017
#
# **Course:** Deep Learning in Cybersecurity (Astana IT University, 2026–2027)
#
# **Task:** binary flow classification, `BENIGN` (0) vs `ATTACK` (1), with the original attack-type label kept
# for per-class analysis. Models: Logistic Regression, HistGradientBoosting, and a residual PyTorch MLP.
#
# **Structure**
# - Part A: EDA, leakage audit, leak-free split, train-only preprocessing
# - Part B: classical baselines (LR, HGB), validation tuning, timing
# - Part C: PyTorch MLP, imbalance-aware loss, early stopping, threshold calibration
# - Part D: 3-seed benchmark, regime-shift stress test, error analysis
#
# **Data source.** CIC-IDS2017, `MachineLearningCVE` CSV release (8 files, 2,830,743 flows).
# Official page: https://www.unb.ca/cic/datasets/ids-2017.html. The files were downloaded from an
# unmodified Hugging Face mirror (`c01dsnap/CIC-IDS2017`), because the official direct link now requires a registration form.
# The row count matches the official release; SHA-256 hashes are listed below so the copy can be verified.
#
# > I. Sharafaldin, A. H. Lashkari, A. A. Ghorbani. *Toward Generating a New Intrusion Detection Dataset and
# > Intrusion Traffic Characterization.* ICISSP 2018.

# %%
import os, time, glob, hashlib, platform, copy, random, subprocess, warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import sklearn
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import (average_precision_score, precision_recall_curve, precision_score,
                             recall_score, f1_score, confusion_matrix, roc_auc_score,
                             balanced_accuracy_score, ConfusionMatrixDisplay)

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 60)
pd.set_option("display.max_rows", 120)
sns.set_theme(style="whitegrid", context="notebook")

DATA_DIR = "data/MachineLearningCVE"   # notebook is run from the assignment folder
OUT_DIR = "results"
os.makedirs(OUT_DIR, exist_ok=True)

# Chronological order of the capture (Mon 3 Jul – Fri 7 Jul 2017)
DAY_ORDER = [
    "Monday-WorkingHours.pcap_ISCX.csv",
    "Tuesday-WorkingHours.pcap_ISCX.csv",
    "Wednesday-workingHours.pcap_ISCX.csv",
    "Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv",
    "Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv",
    "Friday-WorkingHours-Morning.pcap_ISCX.csv",
    "Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv",
    "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv",
]
SHIFT_FILE = "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv"   # held out entirely (Part D.2)
SPLIT_FRACS = (0.70, 0.15, 0.15)
SEEDS = [42, 1024, 2026]
FPR_BUDGET = 0.01          # operating-point constraint: at most 1% of benign flows flagged on validation
TUNE_SUBSAMPLE = 300_000   # rows of Train used for hyper-parameter grids (final models use all of Train)
N_THREADS = 8
torch.set_num_threads(N_THREADS)
DEVICE = torch.device("cpu")   # CPU for bit-reproducible seeds and comparable timing across all three models


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def short(fn):
    return fn.replace(".pcap_ISCX.csv", "").replace("WorkingHours", "WH").replace("workingHours", "WH")


try:
    cpu = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip()
    ram = int(subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True).stdout) / 2**30
except Exception:
    cpu, ram = platform.processor(), float("nan")
print(f"Hardware : {cpu}, {ram:.0f} GB RAM, {os.cpu_count()} logical cores, torch threads = {N_THREADS}")
print(f"Platform : {platform.platform()}  |  Python {platform.python_version()}")
print(f"Versions : torch {torch.__version__}, sklearn {sklearn.__version__}, pandas {pd.__version__}, numpy {np.__version__}")

# %% [markdown]
# ### Data provenance

# %%
def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


prov = pd.DataFrame([{"file": fn, "size_MB": round(os.path.getsize(os.path.join(DATA_DIR, fn)) / 1e6, 1),
                      "sha256": sha256(os.path.join(DATA_DIR, fn))} for fn in DAY_ORDER])
prov

# %% [markdown]
# ---
# # Part A — Leakage-free data engineering & split audit
# ## A.1 Loading
# Three quirks of the raw CSVs are handled here:
# - column names have leading spaces, so they are stripped;
# - `Fwd Header Length` appears twice, and pandas renames the second one `Fwd Header Length.1`;
# - the Thursday web-attack labels contain a broken byte (`Web Attack � Brute Force`), so they are normalised to `Web Attack - …`.
#
# Two bookkeeping columns are added: `day_file` (capture file) and `row_in_file` (row position). Row position is used as
# a proxy for capture time, because this CSV release contains **no Timestamp column**. Neither column is ever used as a model feature.

# %%
t0 = time.perf_counter()
frames = []
for fn in DAY_ORDER:
    d = pd.read_csv(os.path.join(DATA_DIR, fn), encoding="latin-1", low_memory=False)
    d.columns = d.columns.str.strip()
    d["Label"] = d["Label"].str.strip().str.replace(r"^Web Attack.*?(Brute Force|XSS|Sql Injection)$",
                                                    r"Web Attack - \1", regex=True)
    d["day_file"] = fn
    d["row_in_file"] = np.arange(len(d))
    frames.append(d)
df = pd.concat(frames, ignore_index=True)
del frames
META = ["Label", "day_file", "row_in_file"]
RAW_FEATS = [c for c in df.columns if c not in META]
df["y"] = (df["Label"] != "BENIGN").astype(np.int8)
print(f"Loaded in {time.perf_counter() - t0:.1f}s; shape = {df.shape}  ({len(RAW_FEATS)} raw feature columns)")
print(f"Memory: {df.memory_usage(deep=True).sum() / 2**30:.2f} GB")

# %% [markdown]
# ## A.2 Exploratory audit
# ### Class counts

# %%
cls = (df.groupby("Label").agg(count=("y", "size"), files=("day_file", lambda s: ", ".join(sorted({short(x) for x in s}))))
         .sort_values("count", ascending=False))
cls["share_%"] = (100 * cls["count"] / len(df)).round(4)
print(f"Total flows: {len(df):,} | BENIGN {int((df.y == 0).sum()):,} ({100 * (df.y == 0).mean():.2f}%) | "
      f"ATTACK {int(df.y.sum()):,} ({100 * df.y.mean():.2f}%) | imbalance ratio {(df.y == 0).sum() / df.y.sum():.1f}:1")
display(cls)

fig, ax = plt.subplots(figsize=(9, 5))
ax.barh(cls.index[::-1], cls["count"][::-1], color=["#4C72B0" if i == "BENIGN" else "#DD8452" for i in cls.index[::-1]])
ax.set_xscale("log"); ax.set_xlabel("flows (log scale)"); ax.set_title("CIC-IDS2017 class distribution (full dataset)")
for i, v in enumerate(cls["count"][::-1]):
    ax.text(v * 1.1, i, f"{v:,}", va="center", fontsize=8)
plt.tight_layout(); plt.show()

# %% [markdown]
# ### Missing values, ±Inf, negative values

# %%
X_raw = df[RAW_FEATS]
num_audit = pd.DataFrame({
    "NaN": X_raw.isna().sum(),
    "+Inf": np.isposinf(X_raw).sum(),
    "-Inf": np.isneginf(X_raw).sum(),
    "negative": (X_raw < 0).sum(),
})
print(f"Total NaN cells: {int(num_audit['NaN'].sum()):,} | +Inf cells: {int(num_audit['+Inf'].sum()):,} | "
      f"-Inf cells: {int(num_audit['-Inf'].sum()):,}")
print(f"Rows with any NaN: {int(X_raw.isna().any(axis=1).sum()):,} | rows with any ±Inf: {int(np.isinf(X_raw).any(axis=1).sum()):,}")
display(num_audit[(num_audit > 0).any(axis=1)].sort_values("negative", ascending=False))

# %% [markdown]
# ### Constant / near-constant columns and duplicated columns

# %%
nunique = X_raw.nunique(dropna=False)
top_share = X_raw.apply(lambda c: c.value_counts(dropna=False).iloc[0] / len(c))
const_cols = nunique[nunique <= 1].index.tolist()
near_const_cols = [c for c in RAW_FEATS if c not in const_cols and top_share[c] >= 0.999]
print(f"Constant columns ({len(const_cols)}): {const_cols}")
print(f"Near-constant columns, top value share ≥ 99.9% ({len(near_const_cols)}):")
display(pd.DataFrame({"n_unique": nunique[near_const_cols], "top_value_share": top_share[near_const_cols].round(6)}))

col_hash = {c: pd.util.hash_pandas_object(X_raw[c], index=False).values for c in RAW_FEATS}
dup_col_pairs = []
for i, a in enumerate(RAW_FEATS):
    for b in RAW_FEATS[i + 1:]:
        if b not in const_cols and a not in const_cols and np.array_equal(col_hash[a], col_hash[b]):
            dup_col_pairs.append((a, b))
print(f"Identical (duplicated) column pairs: {dup_col_pairs}")

# %% [markdown]
# ### Duplicate records

# %%
row_hash = pd.Series(pd.util.hash_pandas_object(X_raw, index=False).values, index=df.index)
df["fhash"] = row_hash
dup_feat_label = df.duplicated(subset=["fhash", "Label"]).sum()
dup_feat = df["fhash"].duplicated().sum()
lab_per_hash = df.groupby("fhash")["Label"].nunique()
conflict_hashes = lab_per_hash[lab_per_hash > 1].index
n_conflict_rows = df["fhash"].isin(conflict_hashes).sum()
print(f"Exact duplicate rows (features + label): {dup_feat_label:,} ({100 * dup_feat_label / len(df):.2f}%)")
print(f"Duplicate feature vectors (ignoring label): {dup_feat:,}")
print(f"Feature vectors carrying >1 different label (label conflicts): {len(conflict_hashes):,} vectors, {n_conflict_rows:,} rows")
dup_by_label = df[df.duplicated(subset=["fhash", "Label"], keep="first")].groupby("Label").size().rename("duplicate_rows")
display(pd.concat([cls["count"], dup_by_label], axis=1).fillna(0).astype(int)
          .assign(dup_share_pct=lambda t: (100 * t.duplicate_rows / t["count"]).round(1)))

# %% [markdown]
# **EDA findings**
# - **Imbalance:** 80.3% BENIGN vs 19.7% attacks overall, but very uneven across attack types: DoS Hulk has 231k flows,
#   while Heartbleed has 11, SQL injection 21 and Infiltration 36.
# - **NaN / ±Inf:** 1,358 NaN cells, all in `Flow Bytes/s`, and 4,376 +Inf cells in `Flow Bytes/s` / `Flow Packets/s`.
#   Both come from flows with `Flow Duration` = 0 (division by zero inside CICFlowMeter). There is no −Inf.
# - **Negative values:** `Init_Win_bytes_*` = −1 in about 1–1.4M rows. This is a sentinel ("no window observed"), not an error,
#   so it is kept as a value. A handful of negative durations/IATs are CICFlowMeter clock artifacts.
# - **Constant columns:** 8, all of them bulk-rate and Bwd PSH/URG flags. **Near-constant:** 4 flag counts with ≥ 99.9% one value.
# - **Identical columns:** 5 pairs, e.g. `Total Fwd Packets` = `Subflow Fwd Packets`, `Fwd PSH Flags` = `SYN Flag Count`,
#   and the duplicated `Fwd Header Length`.
# - **Duplicates:** 308,381 exact duplicate rows (10.9%). They are concentrated in PortScan (43%), SSH-Patator (45%),
#   FTP-Patator and DoS Hulk (25%), because automated attack tools generate identical flows.
#   698 feature vectors appear with **conflicting labels** (7,020 rows), so some irreducible error exists even for a perfect model.

# %% [markdown]
# ## A.3 Identifier / leakage audit
# **Identifier columns.** The full CIC-IDS2017 flow export has `Flow ID`, `Source IP`, `Source Port`, `Destination IP` and
# `Timestamp`. The `MachineLearningCVE` release already removed them. The check below confirms this.
# The only identifier left is `Destination Port`.
#
# **Why drop `Destination Port`:** in this testbed every attack goes to one fixed service (FTP-Patator → 21, SSH-Patator → 22,
# DoS/Web → 80, …). A model would learn "port 22 ⇒ attack" instead of learning flow behaviour. That shortcut fails as soon as
# an attacker uses a different port or benign SSH traffic grows. The table shows how close to a perfect label proxy the port is.

# %%
id_like = ["Flow ID", "Source IP", "Src IP", "Destination IP", "Dst IP", "Source Port", "Src Port", "Timestamp"]
print("Identifier columns present:", [c for c in id_like if c in df.columns] or "none", "| Destination Port present:", "Destination Port" in df.columns)
port_tab = (df.groupby("Label")["Destination Port"]
              .agg(n_distinct_ports="nunique",
                   top_port=lambda s: int(s.mode().iloc[0]),
                   top_port_share=lambda s: round(s.value_counts(normalize=True).iloc[0], 3)))
display(port_tab.sort_values("top_port_share", ascending=False))

# %% [markdown]
# **Result:** 12 of 15 labels hit a single port 100% of the time; only BENIGN, Bot and PortScan (which scans 1,000 ports) vary.
# Keeping `Destination Port` would let a model "detect" SSH-Patator from port 22 alone, so it is dropped.

# %% [markdown]
# ## A.4 Leak-free split (70 / 15 / 15) and shift slice
# **Design**
# 1. **Regime-shift slice:** the whole `Friday-Afternoon-DDoS` capture is held out before anything is fitted. Its attack type (DDoS/LOIC)
#    never appears in training, so it is an *unseen attack scenario* for Part D.2.
# 2. **Main split:** each of the other 7 capture files is cut into **contiguous, chronological blocks**: the first 70% of rows → Train,
#    the next 15% → Validation, the last 15% → Test. Rows are never shuffled across blocks. Every split therefore contains
#    every capture day, but no time window is shared between splits.
# 3. **Group key** = `capture_file # block`, the unit that is never split. Because the key is built from the block, its disjointness is
#    true by construction. The real evidence of no overlap is twofold:
#    - the **strictly ordered row ranges** per file (train rows < val rows < test rows);
#    - the **cross-split hash check** below, which proves no Val/Test feature vector also occurs in Train.
#
# **Stated assumption:** row order inside a file approximates capture order. With no timestamp in this release this cannot be proven,
# but the attacks appear in contiguous runs consistent with the published attack schedule.

# %%
is_shift = df["day_file"] == SHIFT_FILE
file_len = df.groupby("day_file")["row_in_file"].transform("max") + 1
pos = df["row_in_file"] / file_len
df["split"] = np.where(is_shift, "shift",
               np.where(pos < SPLIT_FRACS[0], "train",
               np.where(pos < SPLIT_FRACS[0] + SPLIT_FRACS[1], "val", "test")))
df["group_key"] = df["day_file"].map(short) + "#" + df["split"]

keys = {s: set(df.loc[df.split == s, "group_key"]) for s in ["train", "val", "test", "shift"]}
for a in keys:
    for b in keys:
        if a < b:
            assert keys[a].isdisjoint(keys[b]), (a, b)
print("Group keys pairwise disjoint across train/val/test/shift: OK")

ranges = (df[~is_shift].groupby(["day_file", "split"])["row_in_file"].agg(["min", "max", "size"])
            .unstack("split").swaplevel(axis=1).sort_index(axis=1))
for fn in ranges.index:
    assert ranges.loc[fn, ("train", "max")] < ranges.loc[fn, ("val", "min")] <= ranges.loc[fn, ("val", "max")] < ranges.loc[fn, ("test", "min")]
print("Row ranges per file are strictly ordered train < val < test (no interleaving): OK")
ranges.index = ranges.index.map(short)
display(ranges[[(s, m) for s in ["train", "val", "test"] for m in ["min", "max", "size"]]])

sizes = df["split"].value_counts().reindex(["train", "val", "test", "shift"])
main_n = sizes[["train", "val", "test"]].sum()
print("Split sizes (before de-duplication):")
display(pd.DataFrame({"rows": sizes, "share_of_main_%": (100 * sizes / main_n).round(2)}))

# %% [markdown]
# ### Cross-split duplicate leakage
# CIC-IDS2017 contains many identical flow records (A.2). If an identical feature vector is in both Train and Test, the test score
# partly measures memorisation. So:
# - exact duplicates (features + label) are removed **inside** each split;
# - any Validation / Test / Shift row whose feature vector **also occurs in Train** is removed.
#   Only the evaluation side is filtered; Train is never filtered using information from the other splits.

# %%
before = df["split"].value_counts()
df = df[~df.duplicated(subset=["split", "fhash", "Label"])]
train_hashes = set(df.loc[df.split == "train", "fhash"])
cross = df["split"].isin(["val", "test", "shift"]) & df["fhash"].isin(train_hashes)
cross_by = df[cross].groupby(["split", "Label"]).size().unstack(0).fillna(0).astype(int)
df = df[~cross].copy()
after = df["split"].value_counts()
dedup_report = pd.DataFrame({"before": before, "after_within_dedup_and_cross_filter": after}).reindex(["train", "val", "test", "shift"])
dedup_report["removed"] = dedup_report.iloc[:, 0] - dedup_report.iloc[:, 1]
display(dedup_report)
print("Rows removed from evaluation splits because the identical vector exists in Train (by label):")
display(cross_by)
for s in ["val", "test", "shift"]:
    assert set(df.loc[df.split == s, "fhash"]).isdisjoint(train_hashes)
print("No Val/Test/Shift feature vector appears in Train: OK")

# %% [markdown]
# ### Class distribution shift across splits

# %%
dist = df.groupby(["Label", "split"]).size().unstack("split").reindex(columns=["train", "val", "test", "shift"]).fillna(0).astype(int)
dist_pct = (100 * dist / dist.sum()).round(3)
dist_view = dist.astype(str) + "  (" + dist_pct.astype(str) + "%)"
display(dist_view.loc[dist["train"].add(dist.sum(axis=1)).sort_values(ascending=False).index])
summary = df.groupby("split")["y"].agg(rows="size", attacks="sum", attack_rate="mean").reindex(["train", "val", "test", "shift"])
summary["attack_rate"] = (100 * summary["attack_rate"]).round(2)
display(summary)
absent = {s: [l for l in dist.index if l != "BENIGN" and dist.loc[l, s] == 0] for s in ["train", "val", "test"]}
for s, labs in absent.items():
    print(f"Attack types ABSENT from {s:5s}: {labs}")

fig, ax = plt.subplots(figsize=(10, 4.5))
attack_dist = dist_pct.drop(index="BENIGN")[["train", "val", "test"]]
attack_dist.plot(kind="bar", ax=ax, logy=True)
ax.set_ylabel("% of split (log)"); ax.set_title("Attack-type share per split (chronological blocks)")
plt.xticks(rotation=40, ha="right"); plt.tight_layout(); plt.show()

# %% [markdown]
# **What the split audit shows**
# - **Zero overlap:** proven both by group keys and by strictly ordered row ranges in every file. The raw split is exactly
#   70.00 / 15.00 / 15.00% of the main set.
# - **De-duplication:** 188k duplicate rows were removed inside Train. A further 30k Val and 24k Test rows were removed because the
#   identical vector is in Train. These are mostly BENIGN and PortScan, exactly the flows that would have inflated test scores.
# - **Strong distribution shift, by design of the capture:** attacks were launched in bursts, so chronological blocks receive different
#   attack mixes. Attack rate: Train 16.3%, Val 5.2%, Test 4.0%, Shift 58.4%.
#   - DoS Hulk, slowloris, Slowhttptest, FTP-Patator and all Web attacks occur **only in Train**.
#   - DoS GoldenEye is **rare in Train (1,122) but large in Val/Test** (3.8k / 5.4k).
#   - **Heartbleed exists only in Test**, a zero-shot attack.
#   - DDoS exists only in the Shift slice.
#
#   This is harder, and more realistic, than a random split: the test asks "does a detector trained on Monday–Friday mornings
#   recognise the next hour of traffic?", not "can it recognise near-copies of flows it has seen".
# - **Caveat:** Validation contains only 5 attack types (PortScan, DoS GoldenEye, SSH-Patator, Bot, and 4 Infiltration flows), so early
#   stopping and threshold selection are tuned on a narrower attack mix than the full training set.

# %% [markdown]
# ## A.5 Feature audit (Train only)
# Feature decisions use **Train only**, so Validation and Test have no influence on preprocessing.
#
# Two leakage probes:
# 1. **Single-feature separability:** ROC-AUC of each raw feature alone against the binary label (higher of AUC and 1−AUC).
#    A value ≈ 1.0 means one feature almost decides the label by itself. That is either a real signature or a testbed artifact.
# 2. **Capture-session fingerprint:** using **benign traffic only**, how well a depth-4 tree on that single feature identifies
#    *which capture file* the flow came from (balanced accuracy; chance = 1/7). A high value means the feature encodes the capture
#    session rather than attack behaviour. This is the "capture-burst" leakage the brief warns about.

# %%
tr = df[df.split == "train"]
rng = np.random.default_rng(0)
samp = tr.iloc[rng.choice(len(tr), size=min(300_000, len(tr)), replace=False)]

def finite_fill(s):
    s = s.replace([np.inf, -np.inf], np.nan)
    return s.fillna(s.median())

auc_rows = []
ben = tr[tr.y == 0]
ben_s = pd.concat([g.sample(min(len(g), 20_000), random_state=0) for _, g in ben.groupby("day_file")])
ben_fit = ben_s.sample(frac=0.7, random_state=0); ben_hold = ben_s.drop(ben_fit.index)
for c in RAW_FEATS:
    if tr[c].nunique() <= 1:
        auc_rows.append({"feature": c, "single_feat_AUC": np.nan, "session_bal_acc": np.nan}); continue
    a = roc_auc_score(samp["y"], finite_fill(samp[c]))
    tree = DecisionTreeClassifier(max_depth=4, random_state=0).fit(finite_fill(ben_fit[c]).to_frame(), ben_fit["day_file"])
    ba = balanced_accuracy_score(ben_hold["day_file"], tree.predict(finite_fill(ben_hold[c]).to_frame()))
    auc_rows.append({"feature": c, "single_feat_AUC": max(a, 1 - a), "session_bal_acc": ba})
audit = pd.DataFrame(auc_rows).set_index("feature")
print("Top features by single-feature AUC:")
display(audit.sort_values("single_feat_AUC", ascending=False).head(12).round(4))
print("Top features by capture-session fingerprint (benign only, chance = 0.143):")
display(audit.sort_values("session_bal_acc", ascending=False).head(12).round(4))

# %% [markdown]
# ### Feature decisions
# Rules (all computed on Train):
# - **Drop** `Destination Port` (identifier / service shortcut, see A.3).
# - **Drop** columns that are constant in Train (zero information; they also break standardisation).
# - **Drop** the second member of each identical column pair (`Fwd Header Length.1`).
# - **Drop** the `Init_Win_bytes_*` features as testbed artifacts **if** the probes flag them: session balanced accuracy ≥ 0.5
#   **and** single-feature AUC ≥ 0.9. (The initial TCP window is set by the OS of the attacker/victim machine, so it can identify
#   hosts in this testbed rather than attack behaviour.)
# - **Retain** everything else, recording each feature's probe scores in the table.
#
# **Outcome of the probes.** No single feature is a near-perfect label proxy: the best single-feature AUC is 0.74 (`Bwd Packet Length Std`).
# No feature fingerprints the capture session strongly either: the best benign-only session balanced accuracy is 0.22 vs chance 0.14.
# So the `Init_Win_bytes_*` rule does **not** fire, and they are kept. Detection therefore needs *combinations* of features,
# which is exactly what the models should learn. In total 14 columns are dropped and 64 kept, and every decision is exported to
# `results/feature_decisions.csv`.

# %%
train_const = [c for c in RAW_FEATS if tr[c].nunique(dropna=False) <= 1]
dup_drop = [b for a, b in dup_col_pairs if b not in train_const]
for a, b in dup_col_pairs:   # pairs were found on the full data; confirm they are also identical within Train
    assert tr[a].equals(tr[b]), (a, b)
artifact = [c for c in RAW_FEATS if c.startswith("Init_Win_bytes")
            and audit.loc[c, "session_bal_acc"] >= 0.5 and audit.loc[c, "single_feat_AUC"] >= 0.9]
decision = {}
for c in RAW_FEATS:
    if c == "Destination Port":
        decision[c] = ("drop", "identifier / service shortcut (A.3)")
    elif c in train_const:
        decision[c] = ("drop", "constant in Train")
    elif c in dup_drop:
        decision[c] = ("drop", "exact duplicate of another column")
    elif c in artifact:
        decision[c] = ("drop", "testbed/session artifact (fingerprints capture + near-perfect label proxy)")
    elif audit.loc[c, "single_feat_AUC"] >= 0.95:
        decision[c] = ("keep (flagged)", "strong single-feature signal, no session fingerprint")
    elif audit.loc[c, "session_bal_acc"] >= 0.5:
        decision[c] = ("keep (flagged)", "fingerprints capture file, weak label proxy")
    else:
        decision[c] = ("keep", "")
feat_table = pd.DataFrame(decision, index=["action", "reason"]).T.join(audit.round(4))
FEATS = feat_table.index[feat_table.action.str.startswith("keep")].tolist()
feat_table.to_csv(os.path.join(OUT_DIR, "feature_decisions.csv"))
print(f"Kept {len(FEATS)} / {len(RAW_FEATS)} features. Dropped: {feat_table.index[feat_table.action == 'drop'].tolist()}")
display(feat_table.sort_values(["action", "single_feat_AUC"], ascending=[True, False]))

# %% [markdown]
# ## A.6 Preprocessing, fitted strictly on Train
# 1. **±Inf.** `Flow Bytes/s` and `Flow Packets/s` become +Inf when `Flow Duration` = 0, i.e. "extremely fast", not "unknown".
#    So +Inf is replaced by the **Train** column maximum (and −Inf by the Train minimum) rather than imputed.
# 2. **NaN** → `SimpleImputer(median)` fitted on Train.
# 3. **Signed log** `sign(x)·log1p(|x|)`: a fixed function with no fitted state, so it cannot leak. It compresses features
#    that span 8–9 orders of magnitude, which matters a lot for LR and the MLP.
# 4. **StandardScaler** fitted on Train.
#
# Validation, Test and Shift are only *transformed*. The assertions confirm that the fitted objects saw only Train rows.

# %%
class FlowPreprocessor:
    def fit(self, X):
        X = X.astype(np.float64)
        finite = np.where(np.isfinite(X), X, np.nan)
        self.col_max_ = np.nanmax(finite, axis=0)
        self.col_min_ = np.nanmin(finite, axis=0)
        X = self._clip_inf(X)
        self.imputer_ = SimpleImputer(strategy="median").fit(X)
        self.scaler_ = StandardScaler().fit(self._slog(self.imputer_.transform(X)))
        self.n_fit_ = len(X)
        return self

    def _clip_inf(self, X):
        X = X.astype(np.float64, copy=True)
        X = np.where(np.isposinf(X), self.col_max_, X)
        return np.where(np.isneginf(X), self.col_min_, X)

    @staticmethod
    def _slog(X):
        return np.sign(X) * np.log1p(np.abs(X))

    def transform(self, X):
        return self.scaler_.transform(self._slog(self.imputer_.transform(self._clip_inf(X)))).astype(np.float32)


def xy(split_df):
    return split_df[FEATS].to_numpy(np.float64), split_df["y"].to_numpy(np.int64)

parts = {s: df[df.split == s].reset_index(drop=True) for s in ["train", "val", "test", "shift"]}
Xr = {}; Y = {}
for s, p in parts.items():
    Xr[s], Y[s] = xy(p)
prep = FlowPreprocessor().fit(Xr["train"])
X = {s: prep.transform(Xr[s]) for s in parts}
assert prep.n_fit_ == len(parts["train"]) and prep.scaler_.n_samples_seen_ == len(parts["train"])
assert prep.imputer_.n_features_in_ == len(FEATS)
for s in X:
    assert np.isfinite(X[s]).all()
print("Preprocessor fitted on Train only:", prep.n_fit_, "rows. All transformed matrices finite.")
print({s: X[s].shape for s in X})
print("Train-scaled means ≈ 0:", np.abs(X["train"].mean(0)).max().round(4), "| Test-scaled mean abs max:", np.abs(X["test"].mean(0)).max().round(3),
      "(non-zero test means = the real distribution shift between time blocks)")

# %% [markdown]
# ---
# # Shared evaluation utilities
# - **PR-AUC** (= average precision) is threshold-free and is the primary metric, because attacks are the minority class.
# - **Threshold policy (same for every model):** sweep all thresholds on **Validation**. Among thresholds with
#   validation FPR ≤ 1%, take the one with the highest F1 (best precision/recall balance within the false-alarm budget).
#   If no threshold meets the budget, take the lowest-FPR one. The threshold is then **locked** and applied to Test and Shift.
# - Macro-F1 / Weighted-F1 are averaged over the two classes {BENIGN, ATTACK}.

# %%
def select_threshold(y, s, fpr_budget=FPR_BUDGET):
    prec, rec, thr = precision_recall_curve(y, s)
    prec, rec = prec[:-1], rec[:-1]
    P, N = y.sum(), len(y) - y.sum()
    tp = rec * P
    fp = np.where(prec > 0, tp / np.maximum(prec, 1e-12) - tp, 0)
    fpr = fp / N
    f1 = np.where(prec + rec > 0, 2 * prec * rec / np.maximum(prec + rec, 1e-12), 0)
    ok = fpr <= fpr_budget
    i = np.argmax(np.where(ok, f1, -1)) if ok.any() else np.argmin(fpr)
    sweep = pd.DataFrame({"threshold": thr, "precision": prec, "recall": rec, "fpr": fpr, "f1": f1})
    return float(thr[i]), sweep


def evaluate(y, s, thr):
    pred = (s >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    out = {"PR_AUC": average_precision_score(y, s) if y.sum() > 0 else np.nan,
           "Precision": precision_score(y, pred, zero_division=0),
           "Recall": recall_score(y, pred, zero_division=0),
           "Macro_F1": f1_score(y, pred, average="macro", zero_division=0),
           "Weighted_F1": f1_score(y, pred, average="weighted", zero_division=0),
           "FPR": fp / max(fp + tn, 1),
           "TP": tp, "FP": fp, "FN": fn, "TN": tn}
    return out


def ms_per_1000(score_fn, Xm, repeats=3):
    times = []
    for _ in range(repeats):
        t = time.perf_counter(); score_fn(Xm); times.append(time.perf_counter() - t)
    return 1e6 * np.median(times) / len(Xm)   # seconds/row * 1e3 rows * 1e3 ms


def stratified_subsample(y, n, seed=0):
    r = np.random.default_rng(seed)
    idx = np.concatenate([r.choice(np.where(y == k)[0], size=int(round(n * (y == k).mean())), replace=False) for k in [0, 1]])
    return np.sort(idx)

sub_idx = stratified_subsample(Y["train"], TUNE_SUBSAMPLE)
Xsub, ysub = X["train"][sub_idx], Y["train"][sub_idx]
print(f"Tuning subsample: {len(sub_idx):,} rows, attack rate {ysub.mean():.4f} (full Train {Y['train'].mean():.4f})")

# %% [markdown]
# ---
# # Part B — Classical baselines
# Same splits, same `FlowPreprocessor` output, same threshold policy. Hyper-parameters are chosen by **validation PR-AUC**.
# Grids are run on a 300k stratified Train subsample to save time; the selected configuration is then refitted on the **full** Train set.
# ## B.1 Logistic Regression

# %%
lr_grid = []
for C in [0.001, 0.01, 0.1, 1.0, 10.0]:
    m = LogisticRegression(C=C, class_weight="balanced", max_iter=2000)
    t = time.perf_counter(); m.fit(Xsub, ysub); ft = time.perf_counter() - t
    lr_grid.append({"C": C, "val_PR_AUC": average_precision_score(Y["val"], m.predict_proba(X["val"])[:, 1]), "fit_s(sub)": ft})
lr_grid = pd.DataFrame(lr_grid)
BEST_C = float(lr_grid.loc[lr_grid.val_PR_AUC.idxmax(), "C"])
display(lr_grid.round(4)); print("Selected C =", BEST_C)

# %% [markdown]
# Validation PR-AUC peaks at **C = 1.0** (0.858). Stronger regularisation (small C) underfits. C = 10 starts to overfit the Train attack
# mix, which differs from Validation.

# %% [markdown]
# ## B.2 HistGradientBoosting
# `class_weight='balanced'`; internal early stopping is **off** (it would make its own random split of Train), so the number of boosting
# rounds is fixed and only validation data drives model selection.

# %%
hgb_grid = []
for lr_ in [0.05, 0.1]:
    for depth in [6, None]:
        for leaf in [20, 200]:
            m = HistGradientBoostingClassifier(learning_rate=lr_, max_depth=depth, min_samples_leaf=leaf, max_iter=300,
                                               l2_regularization=1.0, early_stopping=False, class_weight="balanced", random_state=0)
            t = time.perf_counter(); m.fit(Xsub, ysub); ft = time.perf_counter() - t
            hgb_grid.append({"learning_rate": lr_, "max_depth": depth, "min_samples_leaf": leaf,
                             "val_PR_AUC": average_precision_score(Y["val"], m.predict_proba(X["val"])[:, 1]), "fit_s(sub)": ft})
hgb_grid = pd.DataFrame(hgb_grid)
best = hgb_grid.loc[hgb_grid.val_PR_AUC.idxmax()]
HGB_PARAMS = dict(learning_rate=float(best.learning_rate), max_depth=None if pd.isna(best.max_depth) else int(best.max_depth),
                  min_samples_leaf=int(best.min_samples_leaf), max_iter=300, l2_regularization=1.0,
                  early_stopping=False, class_weight="balanced")
display(hgb_grid.round(4)); print("Selected:", HGB_PARAMS)

# %% [markdown]
# Unlimited depth with small leaves (`learning_rate` 0.1, `min_samples_leaf` 20) wins with validation PR-AUC 0.988. Depth-6 trees
# cannot carve out the small, irregular attack regions. `l2_regularization`=1.0 and the fixed 300 rounds keep the deep trees in check.

# %% [markdown]
# ---
# # Part C — PyTorch MLP
# ## C.1 Architecture
# ```
# x ─ Linear(d,128) ─ BN ─ GELU ─ Dropout ─┐            stem
#   ┌──────────────────────────────────────┘
#   ├─ ResidualBlock ×2:  h + [Linear ─ BN ─ GELU ─ Dropout ─ Linear ─ BN] → GELU
#   └─ Linear(128,32) ─ GELU ─ Dropout ─ Linear(32,1) → logit           bottleneck head
# ```
# **Justified choices**
# - **Residual connections:** each block learns a correction to an identity path. Gradients reach the stem directly, so the
#   6-layer network trains as easily as a shallow one and stays stable under the large `pos_weight`. An ablation against an identical
#   network *without* skips (same parameter count) is reported in C.4.
# - **BatchNorm1d + GELU + Dropout(0.2):** BN offsets the heavy-tailed inputs that remain after scaling; Dropout regularises.
# - **Cosine-annealing LR** with AdamW: large steps early, fine convergence late.
# - **Class imbalance:** `BCEWithLogitsLoss(pos_weight = N_benign / N_attack)` computed on Train.
# - **Early stopping** on validation PR-AUC (patience 6) with restoration of the best checkpoint.

# %%
class ResidualBlock(nn.Module):
    def __init__(self, d, p):
        super().__init__()
        self.f = nn.Sequential(nn.Linear(d, d), nn.BatchNorm1d(d), nn.GELU(), nn.Dropout(p), nn.Linear(d, d), nn.BatchNorm1d(d))
        self.act = nn.GELU()

    def forward(self, x):
        return self.act(x + self.f(x))


class PlainBlock(nn.Module):
    """Same layers and parameter count as ResidualBlock but without the skip connection (ablation)."""
    def __init__(self, d, p):
        super().__init__()
        self.f = nn.Sequential(nn.Linear(d, d), nn.BatchNorm1d(d), nn.GELU(), nn.Dropout(p), nn.Linear(d, d), nn.BatchNorm1d(d))
        self.act = nn.GELU()

    def forward(self, x):
        return self.act(self.f(x))


class IDSMLP(nn.Module):
    def __init__(self, d_in, width=128, n_blocks=2, bottleneck=32, p=0.2, residual=True):
        super().__init__()
        Block = ResidualBlock if residual else PlainBlock
        self.stem = nn.Sequential(nn.Linear(d_in, width), nn.BatchNorm1d(width), nn.GELU(), nn.Dropout(p))
        self.blocks = nn.Sequential(*[Block(width, p) for _ in range(n_blocks)])
        self.head = nn.Sequential(nn.Linear(width, bottleneck), nn.GELU(), nn.Dropout(p), nn.Linear(bottleneck, 1))

    def forward(self, x):
        return self.head(self.blocks(self.stem(x))).squeeze(-1)


def n_params(m):
    return sum(p.numel() for p in m.parameters() if p.requires_grad)


@torch.no_grad()
def mlp_scores(model, Xm, batch=65_536):
    model.eval()
    out = [torch.sigmoid(model(torch.from_numpy(Xm[i:i + batch]))) for i in range(0, len(Xm), batch)]
    return torch.cat(out).numpy()


def train_mlp(Xtr, ytr, Xva, yva, seed, lr, wd, epochs=40, patience=6, batch=2048, residual=True, verbose=True):
    set_seed(seed)
    model = IDSMLP(Xtr.shape[1], residual=residual).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.01)
    pos_weight = torch.tensor(float((ytr == 0).sum() / (ytr == 1).sum()))
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    Xt, yt = torch.from_numpy(Xtr), torch.from_numpy(ytr.astype(np.float32))
    Xv, yv = torch.from_numpy(Xva), torch.from_numpy(yva.astype(np.float32))
    gen = torch.Generator().manual_seed(seed)
    best_ap, best_state, best_ep, wait, hist = -1, None, -1, 0, []
    t0 = time.perf_counter()
    for ep in range(epochs):
        model.train(); perm = torch.randperm(len(Xt), generator=gen); run, nb = 0.0, 0
        for i in range(0, len(Xt), batch):
            idx = perm[i:i + batch]
            if len(idx) < 2:
                continue
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(Xt[idx]), yt[idx]); loss.backward(); opt.step()
            run += loss.item(); nb += 1
        sched.step()
        model.eval()
        with torch.no_grad():
            logits = torch.cat([model(Xv[i:i + 65_536]) for i in range(0, len(Xv), 65_536)])
            vloss = loss_fn(logits, yv).item()
        vap = average_precision_score(yva, torch.sigmoid(logits).numpy())
        hist.append({"epoch": ep + 1, "train_loss": run / nb, "val_loss": vloss, "val_PR_AUC": vap, "lr": opt.param_groups[0]["lr"]})
        if verbose:
            print(f"  ep {ep + 1:2d} train_loss {run / nb:.4f} val_loss {vloss:.4f} val_PR_AUC {vap:.5f}")
        if vap > best_ap + 1e-5:
            best_ap, best_state, best_ep, wait = vap, copy.deepcopy(model.state_dict()), ep + 1, 0
        else:
            wait += 1
            if wait >= patience:
                break
    train_time = time.perf_counter() - t0
    model.load_state_dict(best_state)
    return model, pd.DataFrame(hist), train_time, best_ep

# %% [markdown]
# ## C.2 Tuning AdamW `lr` × `weight_decay` (validation PR-AUC)
# Each configuration is trained on the 300k subsample for at most 15 epochs with seed 42.

# %%
mlp_grid = []
for lr_ in [1e-3, 3e-3]:
    for wd in [1e-4, 1e-2]:
        m, h, tt, be = train_mlp(Xsub, ysub, X["val"], Y["val"], seed=42, lr=lr_, wd=wd, epochs=15, patience=4, verbose=False)
        mlp_grid.append({"lr": lr_, "weight_decay": wd, "best_epoch": be, "val_PR_AUC": h.val_PR_AUC.max(), "train_s(sub)": tt})
mlp_grid = pd.DataFrame(mlp_grid)
b = mlp_grid.loc[mlp_grid.val_PR_AUC.idxmax()]
MLP_LR, MLP_WD = float(b.lr), float(b.weight_decay)
display(mlp_grid.round(5)); print(f"Selected lr={MLP_LR}, weight_decay={MLP_WD}")

# %% [markdown]
# ## C.3 Full training (seed 42), learning curves and threshold calibration

# %%
mlp42, hist42, tt42, be42 = train_mlp(X["train"], Y["train"], X["val"], Y["val"], seed=42, lr=MLP_LR, wd=MLP_WD)
print(f"Trained in {tt42:.1f}s, best epoch {be42} (checkpoint restored), trainable parameters = {n_params(mlp42):,}")

fig, axes = plt.subplots(1, 3, figsize=(15, 4))
axes[0].plot(hist42.epoch, hist42.train_loss, label="train"); axes[0].plot(hist42.epoch, hist42.val_loss, label="validation")
axes[0].set_title("Weighted BCE loss"); axes[0].legend()
axes[1].plot(hist42.epoch, hist42.val_PR_AUC, color="C2"); axes[1].axvline(be42, ls="--", c="k", lw=1, label=f"restored epoch {be42}")
axes[1].set_title("Validation PR-AUC"); axes[1].legend()
axes[2].plot(hist42.epoch, hist42.lr, color="C3"); axes[2].set_title("Learning rate (cosine annealing)")
for a in axes: a.set_xlabel("epoch")
plt.tight_layout(); plt.show()

# %% [markdown]
# **Reading the curves.** Training loss falls smoothly. Validation loss and PR-AUC are **noisy** (PR-AUC oscillates between 0.91
# and 0.99). That is expected here:
# - Validation's attack mix differs from Train: DoS GoldenEye is rare in Train (1.1k flows) but has 3.8k flows in Val, so small boundary moves swing its scores.
# - BatchNorm running statistics shift between epochs.
#
# This is why early stopping keeps the best checkpoint instead of the last one, and why patience is 6 rather than 2–3. Training stopped
# at epoch 21 and restored epoch 15. The gap between train loss (0.02) and validation loss (≈0.05–0.15) reflects the Train → Val
# distribution shift more than classic overfitting.

# %%
s_val42 = mlp_scores(mlp42, X["val"])
thr42, sweep42 = select_threshold(Y["val"], s_val42)
r05 = evaluate(Y["val"], s_val42, 0.5); rT = evaluate(Y["val"], s_val42, thr42)
print(f"Selected threshold = {thr42:.4f}")
display(pd.DataFrame({"t = 0.5": r05, f"t = {thr42:.4f} (selected)": rT}).T[["Precision", "Recall", "FPR", "Macro_F1", "FP", "FN"]].round(5))

fig, axes = plt.subplots(1, 2, figsize=(13, 4))
sw = sweep42.iloc[:: max(1, len(sweep42) // 3000)]
axes[0].plot(sw.threshold, sw.precision, label="precision"); axes[0].plot(sw.threshold, sw.recall, label="recall")
axes[0].plot(sw.threshold, sw.f1, label="F1"); axes[0].plot(sw.threshold, sw.fpr * 10, label="FPR ×10")
axes[0].axvline(thr42, c="k", ls="--", lw=1, label="selected"); axes[0].axvline(0.5, c="grey", ls=":", lw=1, label="0.5")
axes[0].set_xlabel("threshold"); axes[0].set_title("Validation threshold sweep (MLP, seed 42)"); axes[0].legend(fontsize=8)
axes[1].plot(sweep42.fpr, sweep42.recall); axes[1].axvline(FPR_BUDGET, c="r", ls="--", lw=1, label="FPR budget 1%")
axes[1].scatter([rT["FPR"]], [rT["Recall"]], c="k", zorder=5, label="selected"); axes[1].set_xscale("log")
axes[1].set_xlabel("FPR (log)"); axes[1].set_ylabel("recall"); axes[1].set_title("Validation recall vs FPR"); axes[1].legend()
plt.tight_layout(); plt.show()

# %% [markdown]
# **Threshold calibration.** At the default 0.5 the MLP raises 1,310 false alarms on Validation. The selected threshold (≈ 0.77) cuts
# false alarms by **63%** (to 482; FPR 0.15%) for a 1.1-point recall loss. For a SOC analyst that trade is clearly worth it.
# The threshold is now locked; Test never influences it.

# %% [markdown]
# ## C.4 Ablation: residual vs plain blocks (seed 42, same hyper-parameters)

# %%
plain42, histp, ttp, bep = train_mlp(X["train"], Y["train"], X["val"], Y["val"], seed=42, lr=MLP_LR, wd=MLP_WD, residual=False, verbose=False)
abl = pd.DataFrame([
    {"variant": "residual", "params": n_params(mlp42), "best_epoch": be42, "epochs_run": len(hist42), "val_PR_AUC": hist42.val_PR_AUC.max(),
     "test_PR_AUC": average_precision_score(Y["test"], mlp_scores(mlp42, X["test"])), "train_s": tt42},
    {"variant": "plain (no skip)", "params": n_params(plain42), "best_epoch": bep, "epochs_run": len(histp), "val_PR_AUC": histp.val_PR_AUC.max(),
     "test_PR_AUC": average_precision_score(Y["test"], mlp_scores(plain42, X["test"])), "train_s": ttp}])
display(abl.round(5))
fig, ax = plt.subplots(figsize=(6, 3.5))
ax.plot(hist42.epoch, hist42.val_PR_AUC, label="residual"); ax.plot(histp.epoch, histp.val_PR_AUC, label="plain")
ax.set_xlabel("epoch"); ax.set_ylabel("val PR-AUC"); ax.legend(); ax.set_title("Ablation"); plt.tight_layout(); plt.show()

# %% [markdown]
# **Ablation result (one seed).** The residual network reaches higher **Test** PR-AUC (0.951 vs 0.941), but the plain network peaks
# higher on **Validation** (0.991 vs 0.986) and stops earlier. With one seed and a noisy validation curve, the difference is
# within run-to-run variance (the 3-seed std of the residual MLP is ≈ 0.006). It is therefore *not* claimed that residual connections
# improve accuracy here. They are kept for their optimisation benefit: an identity gradient path makes the 6-layer network insensitive
# to depth, which matters if the network is widened or deepened. This is an honest negative/neutral result.

# %% [markdown]
# ---
# # Part D — Multi-seed benchmark, regime shift, error analysis
# ## D.1 Three seeds × three models
# For every seed, each model is (re)trained on the full Train set, its threshold is selected on Validation, and it is evaluated on Test.
# - **LR** with lbfgs is deterministic, so its std is ≈ 0. It is still run per seed for an identical protocol.
# - **HGB** uses the seed for feature binning on >200k rows.
#
# Timing is on the same machine and CPU for all models (no GPU). PyTorch is limited to 8 threads; scikit-learn uses its default
# OpenMP/BLAS threading. Inference = median of 3 passes over the whole Test set, reported as ms per 1,000 flows.
#
# The same loop also scores two **shifted slices** (D.2):
# - **Unseen-day DDoS** — the held-out Friday-afternoon capture: benign traffic from a new time window plus an attack type never seen in training.
# - **Slow-network perturbation** — the Test set with every time-based feature (duration, IAT, active/idle) ×2 and every rate feature (`…/s`) ×0.5,
#   i.e. the same flows observed on a network twice as slow. Counts and lengths are unchanged.

# %%
time_cols = [i for i, c in enumerate(FEATS) if any(k in c for k in ["Duration", "IAT", "Active", "Idle"])]
rate_cols = [i for i, c in enumerate(FEATS) if c.endswith("/s")]
Xr_pert = Xr["test"].copy()
Xr_pert[:, time_cols] *= 2.0
Xr_pert[:, rate_cols] *= 0.5
X["perturbed"] = prep.transform(Xr_pert); Y["perturbed"] = Y["test"]
print(f"Perturbed {len(time_cols)} time features ×2 and {len(rate_cols)} rate features ×0.5")

def hgb_leaves(m):
    try:
        return sum(p.get_n_leaf_nodes() for it in m._predictors for p in it)   # private attribute; size proxy only
    except Exception:
        return m.n_iter_

EVAL_SETS = ["test", "shift", "perturbed"]
records, store = [], {}

for seed in SEEDS:
    set_seed(seed)
    # --- Logistic Regression
    t = time.perf_counter(); lr_m = LogisticRegression(C=BEST_C, class_weight="balanced", max_iter=2000, random_state=seed).fit(X["train"], Y["train"])
    lr_tt = time.perf_counter() - t
    # --- HistGradientBoosting
    t = time.perf_counter(); hgb_m = HistGradientBoostingClassifier(**HGB_PARAMS, random_state=seed).fit(X["train"], Y["train"])
    hgb_tt = time.perf_counter() - t
    # --- MLP (seed 42 already trained above)
    if seed == 42:
        mlp_m, mlp_tt, mlp_hist = mlp42, tt42, hist42
    else:
        mlp_m, mlp_hist, mlp_tt, _ = train_mlp(X["train"], Y["train"], X["val"], Y["val"], seed=seed, lr=MLP_LR, wd=MLP_WD, verbose=False)

    models = {
        "LogReg": (lambda Xm, m=lr_m: m.predict_proba(Xm)[:, 1], lr_tt, X["train"].shape[1] + 1),
        "HGB": (lambda Xm, m=hgb_m: m.predict_proba(Xm)[:, 1], hgb_tt, hgb_leaves(hgb_m)),
        "MLP": (lambda Xm, m=mlp_m: mlp_scores(m, Xm), mlp_tt, n_params(mlp_m)),
    }
    for name, (score_fn, tt, size) in models.items():
        s_val = score_fn(X["val"]); thr, _ = select_threshold(Y["val"], s_val)
        lat = ms_per_1000(score_fn, X["test"])
        for es in EVAL_SETS:
            s = score_fn(X[es])
            records.append({"model": name, "seed": seed, "eval": es, "threshold": thr, "train_s": tt, "ms_per_1k": lat,
                            "size": size, **evaluate(Y[es], s, thr)})
            if seed == 42:
                store[(name, es)] = s
        if seed == 42:
            store[(name, "thr")] = thr; store[(name, "model")] = score_fn
    print(f"seed {seed}: done (LR {lr_tt:.1f}s, HGB {hgb_tt:.1f}s, MLP {mlp_tt:.1f}s)")

res = pd.DataFrame(records)
res.to_csv(os.path.join(OUT_DIR, "all_runs.csv"), index=False)

# %%
METRICS = ["PR_AUC", "Precision", "Recall", "Macro_F1", "Weighted_F1", "FPR"]


def mean_std_table(r, cols):
    g = r.groupby("model")[cols]
    m, s = g.mean(), g.std(ddof=1).fillna(0)
    out = pd.DataFrame(index=m.index)
    for c in cols:
        fmt = "{:.4f} ± {:.4f}" if c in METRICS else ("{:.3f} ± {:.3f}" if c == "ms_per_1k" else "{:.1f} ± {:.1f}")
        out[c] = [fmt.format(a, b) for a, b in zip(m[c], s[c])]
    return out.reindex(["LogReg", "HGB", "MLP"])

test_tab = mean_std_table(res[res["eval"] == "test"], METRICS + ["train_s", "ms_per_1k"])
test_tab["model size"] = (res[res["eval"] == "test"].groupby("model")["size"].first()
                          .reindex(["LogReg", "HGB", "MLP"]).map("{:,}".format)
                          + pd.Series({"LogReg": " coefs", "HGB": " leaves", "MLP": " trainable params"}))
print(f"Held-out TEST, mean ± std over seeds {SEEDS}, threshold selected on validation (FPR budget {FPR_BUDGET:.0%})")
display(test_tab)
test_tab.to_csv(os.path.join(OUT_DIR, "test_table.csv"))

# %% [markdown]
# **Interpretation of the main table**
# - **HGB and MLP are statistically tied on PR-AUC** (0.951 ± 0.008 vs 0.949 ± 0.006). Both are far ahead of Logistic Regression (0.596).
#   The linear model cannot separate attacks such as SSH-Patator, whose difference from benign SSH is a *combination* of packet
#   sizes and timings rather than a monotone trend in one feature. It detects 0.2% of SSH-Patator vs 96% (HGB) and 93% (MLP).
# - **At the operating point** both strong models keep FPR around 0.1% or below. HGB is more precise (0.984 vs 0.965) and more
#   stable across seeds. The MLP's precision/recall std is ≈ 20× larger, because seed-dependent decision boundaries interact with the
#   noisy validation-selected threshold.
# - **Cost:** the MLP is the most expensive to train (≈ 130 s vs 17 s HGB, 11 s LR) but scores **5× faster than HGB**
#   (≈ 0.27 vs 1.5 ms per 1,000 flows). A fixed-size matrix multiply beats walking 300 deep trees. Both are far below any realistic
#   line-rate budget. LR is fastest, at ~0.012 ms per 1,000 flows.
# - **Recall ≈ 0.86 is capped by specific attack types,** not by overall weakness (see D.3). PortScan and SSH-Patator are detected at
#   > 92%, while Bot and Heartbleed are missed by both strong models.

# %% [markdown]
# ## D.2 Regime-shift stress test
# Every model keeps its validation-locked threshold. "Δ" = shifted − test (mean over seeds).

# %%
shift_tabs = {es: mean_std_table(res[res["eval"] == es], METRICS) for es in ["shift", "perturbed"]}
print("Unseen-day DDoS capture (attack type never seen in training):"); display(shift_tabs["shift"])
print("Slow-network perturbation of Test (time ×2, rates ×0.5):"); display(shift_tabs["perturbed"])
mean_by = res.groupby(["model", "eval"])[["PR_AUC", "Recall", "FPR", "Macro_F1"]].mean()
delta = pd.concat({es: mean_by.xs(es, level="eval") - mean_by.xs("test", level="eval") for es in ["shift", "perturbed"]}, axis=1)
print("Δ relative to Test (negative PR-AUC/Recall/F1 or positive FPR = degradation):")
display(delta.reindex(["LogReg", "HGB", "MLP"]).round(4))

fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for ax, met in zip(axes, ["PR_AUC", "Recall", "FPR"]):
    pv = res.groupby(["eval", "model"])[met].mean().unstack("model").reindex(EVAL_SETS)[["LogReg", "HGB", "MLP"]]
    er = res.groupby(["eval", "model"])[met].std().unstack("model").reindex(EVAL_SETS)[["LogReg", "HGB", "MLP"]]
    pv.plot(kind="bar", yerr=er, ax=ax, rot=0, capsize=3); ax.set_title(met); ax.set_xlabel("")
plt.suptitle("Test vs shifted slices (mean ± std over 3 seeds)"); plt.tight_layout(); plt.show()

# %% [markdown]
# **How gracefully do the models degrade?**
#
# *Caveat on PR-AUC:* PR-AUC depends on prevalence. The DDoS slice is 58% attacks vs 4% in Test, so a random classifier already scores
# 0.58 there. LR's PR-AUC "rising" to 0.96 is a base-rate effect, **not** better detection. Recall and FPR at the locked threshold are
# the comparable numbers.
# - **Unseen-day DDoS (new attack type).** All models lose much of their recall. This is the expected failure mode of supervised IDS
#   on a never-seen attack. However, the **MLP degrades most gracefully**: it recovers 54% ± 16% of DDoS flows vs 31% (HGB) and 27% (LR),
#   with FPR still ≤ 0.1%. Per type, the seed-42 MLP catches 63% of DDoS vs 37% for HGB. The MLP's smooth decision function *interpolates*
#   from related training attacks: DDoS/LOIC looks like a scaled-up DoS Hulk, which it has seen. HGB's axis-aligned leaves give
#   "no evidence" scores to regions outside the boxes it carved, so it stays at benign. Both models also show large seed variance on this
#   slice, which is itself a finding: behaviour on unseen attacks is far less predictable than behaviour on the test set.
# - **Slow-network perturbation (time ×2, rate ×0.5).** None of the models degrades (all Δ ≤ 0.01). Two reasons:
#   - after the signed-log transform, ×2 is a constant shift of ln 2 ≈ 0.69 in features whose Train std is 3–6, i.e. well under one
#     standard deviation;
#   - the most informative features are packet-size and count features, which the perturbation leaves untouched.
#
#   This robustness is a direct, positive consequence of the log + standardisation preprocessing.

# %% [markdown]
# ## D.3 Error analysis (seed-42 models)
# ### Confusion matrices and per-attack-type detection

# %%
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for ax, name in zip(axes, ["LogReg", "HGB", "MLP"]):
    pred = (store[(name, "test")] >= store[(name, "thr")]).astype(int)
    ConfusionMatrixDisplay(confusion_matrix(Y["test"], pred), display_labels=["BENIGN", "ATTACK"]).plot(ax=ax, colorbar=False, values_format=",")
    ax.set_title(f"{name} — Test (t={store[(name, 'thr')]:.3f})")
plt.tight_layout(); plt.show()

def per_label_recall(es):
    lab = parts[es]["Label"] if es in parts else parts["test"]["Label"]
    rows = {}
    for name in ["LogReg", "HGB", "MLP"]:
        pred = store[(name, es)] >= store[(name, "thr")]
        rows[name] = pd.Series(pred).groupby(lab.values).mean()
    t = pd.DataFrame(rows); t.insert(0, "n", lab.value_counts())
    t.insert(1, "in_train", [int(dist.loc[l, "train"]) if l in dist.index else 0 for l in t.index])
    return t

print("Detection rate per label on TEST (for BENIGN this is the false-positive rate):")
plr_test = per_label_recall("test"); display(plr_test.round(4))
print("Detection rate per label on the unseen-day DDoS slice:")
display(per_label_recall("shift").round(4))

# %%
# Geometry helper: nearest Train neighbours (standardised feature space), index over the FULL Train set
# so neighbour-label shares are not distorted by class-dependent subsampling.
nn_index = NearestNeighbors(n_neighbors=5, algorithm="brute").fit(X["train"])
tr_labels = parts["train"]["Label"].to_numpy()
rng_ea = np.random.default_rng(0)


def rand_rows(mask, k=3000):
    """Seeded random sample of rows (across all capture days) satisfying mask."""
    idx = np.where(mask)[0]
    return X["test"][np.sort(rng_ea.choice(idx, size=min(k, len(idx)), replace=False))]


def neighbour_report(Xq):
    dist_, ind = nn_index.kneighbors(Xq)
    labs = tr_labels[ind]
    return dist_[:, 0], pd.Series(labs.ravel()).value_counts(normalize=True).round(3)


def z_profile(rows_X, k=8):
    """Mean standardised value of the rows vs Train benign / Train attack means; top-k most deviating features."""
    ben_mu, att_mu = X["train"][Y["train"] == 0].mean(0), X["train"][Y["train"] == 1].mean(0)
    mu = rows_X.mean(0)
    t = pd.DataFrame({"rows_mean_z": mu, "train_benign_mean_z": ben_mu, "train_attack_mean_z": att_mu}, index=FEATS)
    t["closer_to"] = np.where(np.abs(mu - ben_mu) < np.abs(mu - att_mu), "benign", "attack")
    return t.loc[(t.rows_mean_z - t.train_benign_mean_z).abs().sort_values(ascending=False).index[:k]].round(3)

# %% [markdown]
# ### Error case 1 — low-support / unseen attacks missed as BENIGN

# %%
test_lab = parts["test"]["Label"].to_numpy()
att_rec = plr_test.drop(index="BENIGN")
worst = att_rec.assign(avg=att_rec[["LogReg", "HGB", "MLP"]].mean(axis=1)).sort_values("avg").index[:2].tolist()
print("Lowest-recall attack types on Test:", worst)
for lab in worst:
    mask = test_lab == lab
    d0, nb = neighbour_report(X["test"][mask])
    print(f"\n=== {lab}: n_test={mask.sum()}, n_train={int(dist.loc[lab, 'train'])}")
    print("Scores (MLP / HGB / LR) median:",
          [round(float(np.median(store[(m, 'test')][mask])), 4) for m in ["MLP", "HGB", "LogReg"]],
          "| thresholds:", [round(store[(m, 'thr')], 4) for m in ["MLP", "HGB", "LogReg"]])
    print(f"Distance to nearest Train neighbour: median {np.median(d0):.3f} (Test benign median: "
          f"{np.median(neighbour_report(rand_rows(test_lab == 'BENIGN'))[0]):.3f})")
    print("Labels of the 5 nearest Train neighbours:"); display(nb.to_frame("share"))
    display(z_profile(X["test"][mask]))

# %% [markdown]
# **Why these attacks are missed**
# - **Heartbleed (11 flows, 0 in Train): out-of-distribution.** Its nearest Train neighbour is ~200× further away than a typical
#   benign test flow's (median 4.49 vs 0.020). It sits 6–7 standard deviations out on packet-count and header-length features: Heartbleed
#   flows are huge, long-lived TLS sessions on port 444. All 5 nearest Train neighbours are BENIGN, because the only "large, long"
#   flows in Train are benign bulk transfers.
#   - The MLP extrapolates linearly from that benign region and outputs ≈ 0.
#   - HGB at least gives ≈ 0.66, because its extreme-value leaves are shared with some attacks, but that is still below its threshold of 0.89.
#
#   Lesson: supervised models cannot detect a class with no support. This needs anomaly/novelty detection or a signature.
# - **Bot (316 test flows, 1,510 in Train): class overlap plus imbalance.** Bot flows lie *inside* the benign cloud: the nearest-neighbour
#   distance (median 0.011) is even smaller than for benign test flows (0.023), and **92%** of their 5 nearest Train neighbours are BENIGN. Bot (Ares) C&C traffic
#   is small periodic HTTP beacons that look like ordinary web keep-alives at the single-flow level. With 900 benign flows for every
#   Bot flow in Train, the class-weighted loss still places the boundary on the benign side.
#   - LR's coarse linear boundary scores many Bot flows high (median 0.86) but cannot exceed its own threshold of 0.94 without huge FPR.
#   - The useful signal (periodicity *between* flows) is not present in per-flow features at all.

# %% [markdown]
# ### Error case 2 — benign flows causing false positives

# %%
ben_mask = test_lab == "BENIGN"
fp_mask = ben_mask & (store[("MLP", "test")] >= store[("MLP", "thr")])
print(f"MLP false positives on Test: {fp_mask.sum():,} of {ben_mask.sum():,} benign flows "
      f"(also flagged by HGB: {np.mean(store[('HGB', 'test')][fp_mask] >= store[('HGB', 'thr')]):.2%})")
fp_days = parts["test"].loc[fp_mask, "day_file"].map(short).value_counts()
ben_days = parts["test"].loc[ben_mask, "day_file"].map(short).value_counts()
display(pd.DataFrame({"FP": fp_days, "benign": ben_days}).fillna(0).assign(FP_rate=lambda t: (t.FP / t.benign).round(4)).sort_values("FP", ascending=False))
d0, nb = neighbour_report(X["test"][fp_mask])
print("Labels of the 5 nearest Train neighbours of MLP false positives:"); display(nb.to_frame("share").head(8))
display(z_profile(X["test"][fp_mask]))
raw_fp = parts["test"].loc[fp_mask, FEATS]
raw_ben = parts["test"].loc[ben_mask & ~fp_mask, FEATS]
cmp_cols = ["Flow Duration", "Total Fwd Packets", "Total Backward Packets", "Flow Packets/s", "Fwd Packet Length Max", "Bwd Packet Length Max"]
cmp_cols = [c for c in cmp_cols if c in FEATS]
print("Raw medians: MLP false positives vs correctly-passed benign flows")
display(pd.DataFrame({"FP median": raw_fp[cmp_cols].median(), "TN median": raw_ben[cmp_cols].median()}))

# %% [markdown]
# **Why benign flows trigger alarms.** The 600 MLP false positives (0.18% of benign) are not random:
# - **They look like slow DoS.** They are long (median duration 87 ms vs 22 ms), have more forward than backward packets (4 vs 1),
#   have tiny forward payloads (max 6 bytes) and **zero backward payload**, have a low packet rate, and carry a FIN flag
#   (+2 std above the benign mean).
# - **They sit on the border with slow DoS.** 39% of their 5 nearest Train neighbours are attacks (19% DoS Slowhttptest,
#   17% DoS Hulk, 2% slowloris). That is 2.4× the 16.3% attack share of Train; the other 61% are benign.
#   These flows lie in the overlap region between benign traffic and slow-DoS clusters, exactly where a boundary is hardest to place.
# - **Likely real behaviour:** half-open or aborted HTTP connections, TCP keep-alive probes and failed connections. Their geometry
#   coincides with slowloris/Slowhttptest, which also keep connections open with tiny payloads. A per-flow model has no context
#   (e.g. "this client then completed a normal request") to tell them apart.
# - **They concentrate on Monday,** the benign-only day (FP rate 0.34% vs ~0.1% elsewhere). That day has the most diverse benign
#   background traffic, so more such corner cases.
# - **HGB also flags only 22% of them.** Its axis-aligned leaves around Slowhttptest are tighter, while the MLP's smooth boundary
#   extends the DoS region a little into the benign side.

# %% [markdown]
# ### Error case 3 — MLP and HGB disagree

# %%
pm = store[("MLP", "test")] >= store[("MLP", "thr")]
ph = store[("HGB", "test")] >= store[("HGB", "thr")]
yt = Y["test"].astype(bool)
dis = pd.DataFrame({"true": np.where(yt, "ATTACK", "BENIGN"), "MLP": np.where(pm, "ATTACK", "BENIGN"), "HGB": np.where(ph, "ATTACK", "BENIGN")})
print(f"Disagreements: {(pm != ph).sum():,} of {len(pm):,} test flows")
display(dis[pm != ph].value_counts().rename("rows").to_frame())
print("Disagreements by true label:")
display(pd.Series(test_lab[pm != ph]).value_counts().to_frame("rows"))

agree_d, _ = neighbour_report(rand_rows(pm == ph))
dis_d, dis_nb = neighbour_report(X["test"][pm != ph])
print(f"Median distance to nearest Train neighbour: agreement rows {np.median(agree_d):.3f} vs disagreement rows {np.median(dis_d):.3f}")
for title, m in [("HGB right, MLP wrong", (ph == yt) & (pm != yt)), ("MLP right, HGB wrong", (pm == yt) & (ph != yt))]:
    if m.sum() == 0:
        print(f"\n{title}: none"); continue
    print(f"\n{title}: {m.sum():,} rows; labels:", pd.Series(test_lab[m]).value_counts().head(5).to_dict())
    display(z_profile(X["test"][m], k=6))

# %% [markdown]
# **Why the two strong models disagree** (962 flows, 0.3% of Test)
# - **Disagreements happen where Train data is sparse.** The median distance to the nearest Train neighbour is **0.207** for
#   disagreement rows vs **0.020** for agreement rows (≈ 10× further). Where data is dense both models learn the same boundary.
#   Where it is sparse, each model's *inductive bias* decides:
#   - HGB extends axis-aligned boxes;
#   - the MLP extends smooth, roughly linear surfaces.
# - **HGB right, MLP wrong (825 rows):** mostly **DoS GoldenEye** (317) and benign flows (468).
#   - GoldenEye has only 1,122 Train flows but 5.4k Test flows. Its rows have low minimum packet lengths and FIN flags, a narrow,
#     axis-aligned pattern that HGB isolates with a few threshold splits.
#   - The MLP, trained on 172k DoS Hulk flows, smooths GoldenEye into the Hulk region only partially.
#   - The benign flows are the FIN-heavy, payload-free ones from error case 2.
# - **MLP right, HGB wrong (137 rows):** mostly PortScan and benign rows with unusual `URG` flags and packet rates. Each of these sits
#   just past the edge of an HGB leaf, where a hard threshold flips the decision. The MLP's continuous response changes gradually there.
# - **Takeaway:** the models make *different* errors. A simple score average or a "flag if either fires" rule would trade some FPR for
#   recall on GoldenEye and unseen attacks. That is a natural next step.

# %% [markdown]
# ---
# # Conclusions
# 1. **Leakage control changes the story.** With chronological, per-capture blocks and cross-split de-duplication, the test includes
#    attacks the model has barely or never seen. PR-AUC ≈ 0.95 is far below the ≈ 0.99+ usually reported with random row splits,
#    and much more honest.
# 2. **HGB and the residual MLP tie on in-distribution detection** (PR-AUC 0.951 vs 0.949). HGB is more precise and more seed-stable.
#    The MLP is 5× faster at inference and **degrades more gracefully on an unseen attack type** (DDoS recall 54% vs 31%).
# 3. **Logistic Regression is not enough** (PR-AUC 0.60): CIC-IDS2017 attack signatures are non-linear combinations of features.
# 4. **Threshold calibration matters:** moving from 0.5 to a validation-chosen threshold removed ~63% of false alarms at almost no
#    recall cost.
# 5. **Remaining errors are structural, not tuning problems:** zero-shot attacks (Heartbleed), attacks that overlap benign traffic at
#    the per-flow level (Bot), and benign corner cases that look like slow DoS. Fixing them needs novelty detection or cross-flow
#    (host/time-window) features, not a bigger MLP.
#
# **Limitations**
# - Row order is used as a proxy for time, because this release has no timestamp.
# - There is no embargo gap between blocks, so the flows of one attack burst can sit on both sides of a block boundary.
#   The cross-split de-duplication removes identical flows there, but near-identical ones remain.
# - Validation contains only 5 attack types.
# - Hyper-parameter grids ran on a 300k subsample.
# - The ablation is a single seed.
# - Binary F1 (2 classes) is reported; per-type recall is given separately.
#
# # References & disclosure
# - Sharafaldin, I., Lashkari, A. H., Ghorbani, A. A. (2018). *Toward Generating a New Intrusion Detection Dataset and Intrusion Traffic
#   Characterization.* ICISSP. Dataset: https://www.unb.ca/cic/datasets/ids-2017.html (CSV mirror: Hugging Face `c01dsnap/CIC-IDS2017`).
# - Engelen, G., Rimmer, V., Joosen, W. (2021). *Troubleshooting an Intrusion Detection Dataset: the CICIDS2017 Case Study.* IEEE SPW.
#   Background for the duplicate / artifact issues audited in Part A.
# - Libraries: PyTorch, scikit-learn, pandas, NumPy, matplotlib, seaborn.
#
# **Generative-AI disclosure.** An AI coding assistant (Claude, Anthropic) generated the notebook code, proposed the split and
# evaluation design, and drafted the explanatory text. Every number in the text comes from the executed code above.
#
# *Author's verification (to be completed by the author):* _describe here what you personally checked, re-ran or changed._
