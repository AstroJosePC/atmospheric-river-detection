"""Phase 3: linear probes, logit decomposition, and TCAV.

Probes (ridge regression, or ridge classification for flags and position)
read physical concepts out of pooled activations (global average and
global max of each block, and the head's pre-ReLU hidden layer). Every score is
compared with the same probe on randomly initialized networks and with an
input-statistics control, because random convolutions already encode simple
statistics such as max and mean IVT. Regularization is chosen by
leave-one-winter-out cross-validation over the training winters; scores are
reported on the validation and test winters.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr, ttest_ind
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, Ridge, RidgeClassifier, RidgeCV
from sklearn.metrics import accuracy_score, r2_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, SplineTransformer, StandardScaler

from . import plots
from .bootstrap import block_bootstrap
from .common import (Hooks, activations, forward_device, grad_device, load_data, load_model, logits,
                     pooled, random_model, standardize, update_hypotheses, write_json)
from .concepts import load_concepts
from .config import InterpretConfig

PROBE_LAYERS = ("pool1", "pool2", "pool3", "hidden_pre")

# Continuous targets: (column, transform, restrict to AR patches)
CONTINUOUS = {
    "log_parent_length": ("parent_length_km", np.log, True),
    "log_parent_aspect": ("parent_aspect", np.log, True),
    "parent_inside_frac": ("parent_inside_frac", None, True),
    "parent_centroid_lat": ("parent_centroid_lat", None, True),
    "flank_contrast": ("flank_contrast", None, True),
    "log_inpatch_aspect": ("inpatch_aspect", np.log, True),
    "ar_frac": ("ar_frac", None, False),
    "log_max_ivt": ("max_ivt", np.log1p, False),
    "log_mean_ivt": ("mean_ivt", np.log1p, False),
}
BINARY = {"y": "y", "nearmiss_present": "nearmiss_present", "parent_landfall": "parent_landfall",
          "truncated": "truncated"}
INPUT_STATS = ["max_ivt", "mean_ivt", "frac_ge250", "frac_ge500", "frac_ge750"]
INPATCH_GEOM = ["ar_frac", "inpatch_length_km", "inpatch_width_km", "inpatch_aspect",
                "inpatch_cos2", "inpatch_sin2"]

# Logit decomposition groups
RULE = ["ar_frac", "parent_log_length_f", "parent_log_aspect_f", "parent_centroid_lat_f", "frac_ge250"]
INTENSITY = ["log_max_ivt", "log_mean_ivt", "frac_ge500", "frac_ge750"]
NEARMISS = ["nearmiss_frac", "nearmiss_present_f", "nearmiss_fail_length_f", "nearmiss_fail_aspect_f",
            "nearmiss_fail_lat_f"]
CONTEXT = ["flank_contrast_f", "parent_inside_frac_f", "parent_landfall_f", "patch_land_frac_f",
           "inpatch_aspect_f", "has_ar_f"]
CATEGORICAL = ["pos", "month"]


def prepare_concepts(con: pd.DataFrame) -> pd.DataFrame:
    """Derived columns used by probes and the logit model (NaN-filled copies end in _f)."""
    c = con.copy()
    ang = np.deg2rad(c["inpatch_orientation_deg"].astype(float))
    c["inpatch_cos2"], c["inpatch_sin2"] = np.cos(2 * ang), np.sin(2 * ang)
    c["log_max_ivt"], c["log_mean_ivt"] = np.log1p(c["max_ivt"]), np.log1p(c["mean_ivt"])
    c["parent_log_length_f"] = np.log(c["parent_length_km"]).fillna(0.0)
    c["parent_log_aspect_f"] = np.log(c["parent_aspect"]).fillna(0.0)
    c["parent_centroid_lat_f"] = c["parent_centroid_lat"].fillna(0.0)
    for k in ("nearmiss_present", "nearmiss_fail_length", "nearmiss_fail_aspect", "nearmiss_fail_lat",
              "flank_contrast", "parent_inside_frac", "parent_landfall", "patch_land_frac",
              "inpatch_aspect", "has_ar"):
        c[f"{k}_f"] = c[k].astype(float).fillna(0.0)
    return c


# --- Probing machinery ------------------------------------------------------
def _fit_probe(Xtr, ytr, groups, kind: str, alphas):
    """Choose alpha by leave-one-winter-out CV, refit on all training rows."""
    n_groups = len(np.unique(groups))
    cv = GroupKFold(n_splits=min(n_groups, 9)) if n_groups >= 2 else None

    def make(alpha):
        # Ridge regression / ridge classification: linear probes that stay fast across the
        # (target x layer x network x seed x fold x alpha) grid
        if kind == "continuous":
            return make_pipeline(StandardScaler(), Ridge(alpha=alpha))
        return make_pipeline(StandardScaler(), RidgeClassifier(alpha=alpha))

    def score(model, X, y):
        if kind == "continuous":
            return r2_score(y, model.predict(X))
        if kind == "binary":
            return roc_auc_score(y, model.decision_function(X)) if len(np.unique(y)) == 2 else np.nan
        return accuracy_score(y, model.predict(X))

    best, best_alpha, cv_scores = -np.inf, alphas[0], {}
    for a in alphas:
        if cv is None:
            break
        s = []
        for tr, va in cv.split(Xtr, ytr, groups):
            if kind != "continuous" and len(np.unique(ytr[tr])) < 2:
                continue
            m = make(a).fit(Xtr[tr], ytr[tr])
            s.append(score(m, Xtr[va], ytr[va]))
        cv_scores[a] = float(np.nanmean(s)) if s else np.nan
        if np.isfinite(cv_scores[a]) and cv_scores[a] > best:
            best, best_alpha = cv_scores[a], a
    model = make(best_alpha).fit(Xtr, ytr)
    return model, best_alpha, cv_scores.get(best_alpha, np.nan), score


def probe(F: dict, target: np.ndarray, kind: str, groups: np.ndarray, alphas, masks: dict) -> dict:
    """F[split] features, target per split (dict), masks[split] rows to use."""
    tr = masks["train"]
    if tr.sum() < 20 or (kind != "continuous" and len(np.unique(target["train"][tr])) < 2):
        return {"cv": np.nan, "val": np.nan, "test": np.nan, "alpha": np.nan, "n_train": int(tr.sum())}
    model, alpha, cv, score = _fit_probe(F["train"][tr], target["train"][tr], groups[tr], kind, alphas)
    out = {"cv": cv, "alpha": alpha, "n_train": int(tr.sum())}
    for s in ("val", "test"):
        m = masks[s]
        ok = m.sum() >= 10 and (kind == "continuous" or len(np.unique(target[s][m])) >= 2)
        out[s] = float(score(model, F[s][m], target[s][m])) if ok else np.nan
    out["_model"] = model
    return out


def layer_features(model, Z: dict, device, batch_size) -> dict:
    """{layer: {split: (N, F)}} pooled features for every probe layer."""
    feats = {l: {} for l in PROBE_LAYERS}
    for s, z in Z.items():
        a = activations(model, z, list(PROBE_LAYERS), device, batch_size, reduce=pooled)
        for l in PROBE_LAYERS:
            feats[l][s] = a[l].astype(np.float64)
    return feats


def _targets(con_by_split: dict) -> dict:
    """{name: (kind, {split: values}, {split: mask})}."""
    out = {}
    for name, (col, fn, ar_only) in CONTINUOUS.items():
        vals, masks = {}, {}
        for s, c in con_by_split.items():
            v = c[col].to_numpy(dtype=float)
            v = fn(v) if fn is not None else v
            m = np.isfinite(v) & (c["has_ar"].to_numpy(bool) if ar_only else True)
            vals[s], masks[s] = np.nan_to_num(v), m
        out[name] = ("continuous", vals, masks)
    for name, col in BINARY.items():
        vals, masks = {}, {}
        for s, c in con_by_split.items():
            v = c[col].astype(float).to_numpy()
            m = np.isfinite(v)
            if name == "truncated":
                m &= c["has_ar"].to_numpy(bool)
            vals[s], masks[s] = np.nan_to_num(v).astype(int), m
        out[name] = ("binary", vals, masks)
    out["position"] = ("multiclass", {s: c["pos"].to_numpy(int) for s, c in con_by_split.items()},
                       {s: np.ones(len(c), bool) for s, c in con_by_split.items()})
    return out


def run_probe_matrix(icfg, con_by_split, feats_by_net, groups) -> pd.DataFrame:
    targets = _targets(con_by_split)
    input_F = {s: c[INPUT_STATS + INPATCH_GEOM].fillna(0.0).to_numpy(float) for s, c in con_by_split.items()}
    rows = []
    for tname, (kind, vals, masks) in targets.items():
        r = probe(input_F, vals, kind, groups, icfg.probe_alphas, masks)
        rows.append({"target": tname, "kind": kind, "net": "input_stats", "net_kind": "control",
                     "layer": "input", **{k: v for k, v in r.items() if not k.startswith("_")}})
        for net, (net_kind, feats) in feats_by_net.items():
            for layer in PROBE_LAYERS:
                r = probe(feats[layer], vals, kind, groups, icfg.probe_alphas, masks)
                rows.append({"target": tname, "kind": kind, "net": net, "net_kind": net_kind, "layer": layer,
                             **{k: v for k, v in r.items() if not k.startswith("_")}})
        print(f"  probes: {tname}")
    return pd.DataFrame(rows)


# --- H3: whole-river geometry beyond in-patch geometry ----------------------
def incremental_r2(icfg, con_by_split, feats: dict, groups, times_test) -> dict:
    """Delta R^2 on test of (in-patch geometry + activations) over in-patch geometry alone."""
    out = {}
    base_F = {s: c[INPATCH_GEOM + INPUT_STATS].fillna(0.0).to_numpy(float) for s, c in con_by_split.items()}
    for tname in ("log_parent_length", "log_parent_aspect"):
        col, fn, _ = CONTINUOUS[tname]
        vals, masks = {}, {}
        for s, c in con_by_split.items():
            v = fn(c[col].to_numpy(dtype=float))
            masks[s] = np.isfinite(v) & c["has_ar"].to_numpy(bool)
            vals[s] = np.nan_to_num(v)
        rb = probe(base_F, vals, "continuous", groups, icfg.probe_alphas, masks)
        res = {"base_test_r2": rb["test"]}
        for layer in ("pool3", "hidden_pre"):
            aug = {s: np.hstack([base_F[s], feats[layer][s]]) for s in base_F}
            ra = probe(aug, vals, "continuous", groups, icfg.probe_alphas, masks)
            if "_model" not in ra or "_model" not in rb:
                res[layer] = {"delta_r2": np.nan}
                continue
            m = masks["test"]
            yb = rb["_model"].predict(base_F["test"][m])
            ya = ra["_model"].predict(aug["test"][m])
            yt = vals["test"][m]
            ci = block_bootstrap(times_test[m], lambda idx: {
                "delta_r2": r2_score(yt[idx], ya[idx]) - r2_score(yt[idx], yb[idx])},
                n_boot=max(icfg.n_boot // 4, 50), block=icfg.block, seed=icfg.primary_seed,
                ci_level=icfg.ci_level)["delta_r2"]
            res[layer] = {"aug_test_r2": ra["test"], "delta_r2": ci["est"], "lo": ci["lo"], "hi": ci["hi"]}
        out[tname] = res
    return out


# --- Logit decomposition ----------------------------------------------------
def _additive_model(cols: list, cats: list, train: pd.DataFrame):
    """Penalized-spline additive model (a GAM) with binary columns passed through."""
    binary = [c for c in cols if train[c].nunique() <= 2]
    smooth = [c for c in cols if c not in binary]
    pre = [("spline", SplineTransformer(n_knots=6, degree=3, extrapolation="linear"), smooth)]
    if binary:
        pre.append(("binary", "passthrough", binary))
    if cats:
        pre.append(("cat", OneHotEncoder(handle_unknown="ignore"), cats))
    return make_pipeline(ColumnTransformer(pre), RidgeCV(alphas=np.logspace(-3, 3, 13)))


def logit_decomposition(icfg, con_by_split: dict, lg: dict) -> dict:
    tr, te = con_by_split["train"], con_by_split["test"]
    variants = {
        "rule": (RULE, []),
        "rule+intensity": (RULE + INTENSITY, []),
        "full_no_position": (RULE + INTENSITY + NEARMISS + CONTEXT, ["month"]),
        "full": (RULE + INTENSITY + NEARMISS + CONTEXT, CATEGORICAL),
    }
    res, models = {}, {}
    for name, (cols, cats) in variants.items():
        m = _additive_model(cols, cats, tr).fit(tr[cols + cats], lg["train"])
        res[name] = {"train_r2": float(r2_score(lg["train"], m.predict(tr[cols + cats]))),
                     "test_r2": float(r2_score(lg["test"], m.predict(te[cols + cats])))}
        models[name] = m
    resid = lg["test"] - models["rule"].predict(te[RULE])
    corr = {}
    for c in te.columns:
        if c in ("split", "row", "time", "label_time", "season") or not np.issubdtype(te[c].dtype, np.number) \
                and te[c].dtype != bool:
            continue
        v = te[c].astype(float).to_numpy()
        ok = np.isfinite(v)
        if ok.sum() > 20 and np.ptp(v[ok]) > 0:
            corr[c] = float(spearmanr(resid[ok], v[ok])[0])
    all_cols = RULE + INTENSITY + NEARMISS + CONTEXT + CATEGORICAL
    hgb = HistGradientBoostingRegressor(max_iter=300, random_state=0).fit(tr[all_cols], lg["train"])
    base = r2_score(lg["test"], hgb.predict(te[all_cols]))
    rng = np.random.default_rng(icfg.primary_seed)
    importance = {}
    for gname, cols in {"rule": RULE, "intensity": INTENSITY, "nearmiss": NEARMISS, "context": CONTEXT,
                        "position": ["pos"], "month": ["month"]}.items():
        drops = []
        for _ in range(5):
            Xp = te[all_cols].copy()
            perm = rng.permutation(len(Xp))
            Xp[cols] = Xp[cols].to_numpy()[perm]
            drops.append(base - r2_score(lg["test"], hgb.predict(Xp)))
        importance[gname] = float(np.mean(drops))
    pdp = {}
    med = tr[RULE + INTENSITY + NEARMISS + CONTEXT].median()
    for c in ("ar_frac", "parent_log_length_f", "parent_log_aspect_f", "flank_contrast_f", "log_max_ivt"):
        grid = np.quantile(tr[c], np.linspace(0.02, 0.98, 40))
        X = pd.DataFrame([med] * len(grid))
        X[c] = grid
        for k in CATEGORICAL:
            X[k] = tr[k].mode().iloc[0]
        pdp[c] = {"grid": grid, "logit": models["full"].predict(X[RULE + INTENSITY + NEARMISS + CONTEXT + CATEGORICAL])}
    return {"r2": res, "rule_share_of_full": res["rule"]["test_r2"] / max(res["full"]["test_r2"], 1e-9),
            "position_delta_r2": res["full"]["test_r2"] - res["full_no_position"]["test_r2"],
            "residual_spearman": dict(sorted(corr.items(), key=lambda kv: -abs(kv[1]))),
            "hgb_test_r2": float(base), "hgb_group_permutation_drop": importance, "pdp": pdp}


# --- TCAV --------------------------------------------------------------------
def concept_sets(tr: pd.DataFrame, n: int, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    ar = tr["has_ar"].astype(bool)
    fc = tr["flank_contrast"]
    q80 = fc[ar].quantile(0.8) if ar.any() else np.inf
    sets = {
        "elongated_filament": ar & (tr["parent_aspect"] >= 3),
        "broad_nearmiss_plume": tr["nearmiss_present"].astype(bool) & (tr["nearmiss_aspect"] < 2) & (tr["y"] == 0),
        "strong_dry_flank": ar & (fc >= q80),
        "landfalling_river": ar & (tr["parent_landfall"] == 1),
        "truncated_river": ar & (tr["truncated"] == True),  # noqa: E712 (nullable boolean)
    }
    out = {}
    for k, m in sets.items():
        idx = np.flatnonzero(m.to_numpy(bool))
        if len(idx) >= 10:
            out[k] = np.sort(rng.choice(idx, min(n, len(idx)), replace=False))
    return out


def _layer_acts_and_grads(model, Z: np.ndarray, layer: str, device, batch_size: int, need_grad: bool):
    model = model.to(device).eval()
    acts, grads = [], []
    for k in range(0, len(Z), batch_size):
        xb = torch.as_tensor(Z[k:k + batch_size]).unsqueeze(1).to(device)
        with Hooks(model, [layer], keep_grad=need_grad) as h:
            if need_grad:
                model(xb).sum().backward()
            else:
                with torch.no_grad():
                    model(xb)
        a = h.out[layer]
        acts.append(a.detach().reshape(len(xb), -1).float().cpu().numpy())
        if need_grad:
            grads.append(a.grad.detach().reshape(len(xb), -1).float().cpu().numpy())
        model.zero_grad(set_to_none=True)
    return np.concatenate(acts), (np.concatenate(grads) if need_grad else None)


def tcav(icfg, model, ckpt, train, con_tr, test, con_te, device, gdev, seed) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    sets = concept_sets(con_tr, icfg.tcav_n_concept, seed)
    n = icfg.tcav_n_concept
    randoms = [np.sort(rng.choice(len(con_tr), min(n, len(con_tr)), replace=False))
               for _ in range(icfg.tcav_n_random)]
    pos = np.flatnonzero(test["y"] == 1)
    targets = np.sort(rng.choice(pos, min(icfg.tcav_n_targets, len(pos)), replace=False))
    need = np.unique(np.concatenate(list(sets.values()) + randoms)) if sets else np.unique(np.concatenate(randoms))
    rows = []
    Zneed = standardize(train["X"][need], ckpt)
    Zt = standardize(test["X"][targets], ckpt)
    where = {r: k for k, r in enumerate(need)}
    for layer in ("pool3", "hidden_pre"):
        A, _ = _layer_acts_and_grads(model, Zneed, layer, device, icfg.batch_size, False)
        _, G = _layer_acts_and_grads(model, Zt, layer, gdev, icfg.batch_size, True)

        def cav(pos_rows, neg_rows):
            Xa = np.vstack([A[[where[r] for r in pos_rows]], A[[where[r] for r in neg_rows]]])
            ya = np.r_[np.ones(len(pos_rows)), np.zeros(len(neg_rows))]
            clf = LogisticRegression(C=1.0, max_iter=3000).fit(Xa, ya)
            v = clf.coef_.ravel()
            return v / (np.linalg.norm(v) or 1.0)

        def score(v):
            return float(np.mean(G @ v > 0))

        null = [score(cav(randoms[i], randoms[(i + 1) % len(randoms)])) for i in range(len(randoms))]
        for cname, crow in sets.items():
            sc = [score(cav(crow, r)) for r in randoms]
            t = ttest_ind(sc, null, equal_var=False)
            rows.append({"seed": seed, "layer": layer, "concept": cname, "n_concept": len(crow),
                         "tcav_mean": float(np.mean(sc)), "tcav_sd": float(np.std(sc, ddof=1)),
                         "null_mean": float(np.mean(null)), "null_sd": float(np.std(null, ddof=1)),
                         "p_value": float(t.pvalue)})
    df = pd.DataFrame(rows)
    if len(df):
        m = len(df)
        df["p_bonferroni"] = np.minimum(df["p_value"] * m, 1.0)
        df["significant"] = df["p_bonferroni"] < 0.05
    return df


# --- Driver -----------------------------------------------------------------
def run_probes(icfg: InterpretConfig) -> dict:
    out = icfg.phase_dir(3)
    seeds = icfg.available_seeds()
    device = forward_device(icfg)
    con = prepare_concepts(load_concepts(icfg))
    data = {s: load_data(icfg, s) for s in ("train", "val", "test")}
    con_by_split = {s: con[con["split"] == s].sort_values("row").reset_index(drop=True) for s in data}
    if icfg.probe_max_train_patches and len(con_by_split["train"]) > icfg.probe_max_train_patches:
        keep = np.sort(np.random.default_rng(icfg.primary_seed).choice(
            len(con_by_split["train"]), icfg.probe_max_train_patches, replace=False))
        data["train"] = {k: v[keep] if hasattr(v, "__len__") and len(v) == len(data["train"]["y"]) else v
                         for k, v in data["train"].items()}
        con_by_split["train"] = con_by_split["train"].iloc[keep].reset_index(drop=True)
    for s in data:
        assert len(con_by_split[s]) == len(data[s]["y"]), f"concept table rows != {s} patches"
    groups = con_by_split["train"]["season"].to_numpy()
    times_test = data["test"]["time"]

    _, ck0 = load_model(icfg, icfg.primary_seed, "cpu")
    rand_feats = {}
    for r in range(icfg.n_random_nets):
        rm = random_model(ck0["patch_size"], r)
        rand_feats[f"random{r}"] = ("random", layer_features(
            rm, {s: standardize(data[s]["X"], ck0) for s in data}, device, icfg.batch_size))

    matrices, h3, h8, decomp, tc = [], {}, {}, {}, []
    for seed in seeds:
        model, ckpt = load_model(icfg, seed, "cpu")
        Z = {s: standardize(data[s]["X"], ckpt) for s in data}
        feats = layer_features(model, Z, device, icfg.batch_size)
        print(f"Seed {seed}: probe matrix")
        nets = {f"seed{seed}": ("trained", feats)}
        if int(seed) == int(icfg.primary_seed):
            nets.update(rand_feats)
        mat = run_probe_matrix(icfg, con_by_split, nets, groups)
        mat.insert(0, "seed", seed)
        matrices.append(mat)
        h3[int(seed)] = {"trained": incremental_r2(icfg, con_by_split, feats, groups, times_test)}
        h3[int(seed)]["random0"] = incremental_r2(icfg, con_by_split, rand_feats["random0"][1], groups,
                                                  times_test) if int(seed) == int(icfg.primary_seed) else None
        lg = {s: logits(model, Z[s], device, icfg.batch_size) for s in ("train", "test")}
        decomp[int(seed)] = logit_decomposition(icfg, con_by_split, lg)
        pos_rows = mat[(mat["target"] == "position")]
        h8[int(seed)] = {
            "acc_hidden_pre": float(pos_rows[(pos_rows["net"] == f"seed{seed}") &
                                             (pos_rows["layer"] == "hidden_pre")]["test"].iloc[0]),
            "acc_input_stats": float(pos_rows[pos_rows["net"] == "input_stats"]["test"].iloc[0]),
            "position_delta_r2": decomp[int(seed)]["position_delta_r2"]}
        gdev = grad_device(icfg, model, Z["test"])
        tc.append(tcav(icfg, model, ckpt, data["train"], con_by_split["train"], data["test"],
                       con_by_split["test"], device, gdev, int(seed)))
    matrix = pd.concat(matrices, ignore_index=True)
    matrix.to_csv(out / "probe_matrix.csv", index=False)
    tcav_df = pd.concat(tc, ignore_index=True)
    tcav_df.to_csv(out / "tcav.csv", index=False)

    rand_h3 = h3[int(icfg.primary_seed)]["random0"]
    h3v = h3_verdict(h3, rand_h3, icfg)
    h8v = h8_verdict(h8, matrix, icfg)
    h4_tcav = {int(s): g[g["concept"] == "strong_dry_flank"].to_dict(orient="records")
               for s, g in tcav_df.groupby("seed")} if len(tcav_df) else {}
    summary = {"probe_layers": PROBE_LAYERS, "h3_incremental": h3, "h8": h8,
               "logit_decomposition": {s: {k: v for k, v in d.items() if k != "pdp"} for s, d in decomp.items()},
               "tcav_dry_flank": h4_tcav, "H3": h3v, "H8": h8v}
    write_json(out / "summary.json", summary)
    update_hypotheses(icfg, {k: {kk: v[kk] for kk in ("hypothesis", "criterion", "verdict")}
                             for k, v in (("H3", h3v), ("H8", h8v))})
    plots.plot_probe_matrix(matrix, icfg.primary_seed, out / "fig_probe_matrix.png")
    plots.plot_logit_pdp(decomp[int(icfg.primary_seed)], out / "fig_logit_decomposition.png")
    if len(tcav_df):
        plots.plot_tcav(tcav_df, out / "fig_tcav.png")
    print(f"H3: {h3v['verdict']}; H8: {h8v['verdict']}")
    return summary


def h3_verdict(h3: dict, rand: dict | None, icfg) -> dict:
    per = {}
    for seed, d in h3.items():
        ok = []
        for t in ("log_parent_length", "log_parent_aspect"):
            r = d["trained"][t]["hidden_pre"]
            rr = rand[t]["hidden_pre"] if rand else {"delta_r2": 0.0}
            ok.append(bool(np.isfinite(r.get("lo", np.nan)) and r["lo"] > 0 and r["delta_r2"] > rr["delta_r2"]))
        per[seed] = {"length": ok[0], "aspect": ok[1], "support": all(ok), "falsify": not any(ok)}
    need = min(icfg.min_seeds_agree, len(per))
    n_sup = sum(v["support"] for v in per.values())
    n_fal = sum(v["falsify"] for v in per.values())
    return {"hypothesis": "H3: whole-river length and aspect are decodable beyond in-patch geometry",
            "criterion": "Delta R^2 (in-patch geometry + head pre-ReLU units vs in-patch geometry alone) "
                         "for parent log-length and log-aspect has a block-bootstrap CI above 0 and exceeds "
                         f"the random-network Delta R^2; needs {need} of {len(per)} seeds",
            "per_seed": per, "n_support": n_sup, "n_falsify": n_fal,
            "verdict": "supported" if n_sup >= need else "falsified" if n_fal >= need else "inconclusive"}


def h8_verdict(h8: dict, matrix: pd.DataFrame, icfg) -> dict:
    per = {}
    for seed, d in h8.items():
        shortcut = (d["acc_hidden_pre"] - d["acc_input_stats"] > icfg.h8_acc_margin
                    and d["position_delta_r2"] > icfg.h8_delta_r2)
        per[seed] = {**d, "shortcut": bool(shortcut)}
    need = min(icfg.min_seeds_agree, len(per))
    n_short = sum(v["shortcut"] for v in per.values())
    rand = matrix[(matrix["target"] == "position") & (matrix["net_kind"] == "random")
                  & (matrix["layer"] == "hidden_pre")]["test"]
    return {"hypothesis": "H8: the network does not exploit patch position as a base-rate shortcut",
            "criterion": f"shortcut if position accuracy from head units exceeds the input-statistics "
                         f"control by > {icfg.h8_acc_margin} AND adding position to the logit model gains "
                         f"> {icfg.h8_delta_r2} test R^2; H8 falsified if a shortcut appears in {need} of "
                         f"{len(per)} seeds",
            "per_seed": per, "random_net_position_acc": rand.tolist(), "n_shortcut": n_short,
            "verdict": "falsified" if n_short >= need else "supported" if n_short == 0 else "inconclusive"}
