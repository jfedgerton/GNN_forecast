"""Pilot sanity checks for the isolation ranking (Jared, 2026-11-28).

Concern: the USA, China, Russia and India are structurally unique nodes.
If a unique state sits far from the members' centroid BECAUSE it is
unique, removing its ties could pull it toward the centroid and make it
look MORE embedded: an artifact of the centroid measure, not a real
change in embeddedness.

The pilot applies large, unambiguous edits to each focal state's own ties
(remove all ties in a layer or in every layer; remove a fraction q of its
ties; add many new ties) over the window t-i..t, and reports the change
in several embeddedness measures at the encoded year t (h = 0, encoder
only) and at forecast horizons through the GRU. Every measure is oriented
so that POSITIVE = MORE ISOLATED:

  cd          distance to the members-only centroid (the ranking's measure)
  neg_cos     minus mean cosine similarity to the other members
  neg_aff     minus mean inner product z_f . z_j (the training decoder)
  neg_knn     minus mean cosine similarity to the k nearest members
  neg_dec_deg minus decoded weighted degree: sum_j sigmoid(z_f . z_j / T)
  neg_dec_eig minus eigenvector centrality of f in the decoded member graph
              (W_ij = sigmoid(z_i . z_j / T), no self loops), the decoded
              counterpart of the script-17 centrality validation.

Edits follow the ranking's window rules: a year is skipped for an edit if
the layer has no data, an endpoint is not a member, or the edit is a
no-op there. Added ties take the layer-year median weight.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch

from gnn_forecast.diagnostic_v3 import MultiplexTemporalDataset, member_indices
from gnn_forecast.edge_intervention import dyad_mask
from gnn_forecast.feature_intervention import encode_history
from gnn_forecast.forecast_v3 import EmbeddingGRU
from gnn_forecast.heterogeneous_model import HeterogeneousEncoder
from gnn_forecast.isolation_ranking import rollout_batched, _layer_dyads
from gnn_forecast.heuristic_baseline import HeuristicTieModel, apply_edits_adj, predict_many
from gnn_forecast.tie_outcomes import (
    build_spec, fit_calibration, fit_horizon_calibrations, layer_adjacency, outcome_names,
    rescale_calibrations,
    outcomes_from_P, prob_matrices, toggled_dyad_mask, toggled_partner_mask,
)

SEED = 123
MEASURES = ["cd", "cd_fixed_centroid", "neg_cos", "neg_aff", "neg_knn", "neg_dec_deg",
            "neg_dec_eig", "norm"]
# "norm" (||z_f||) is a diagnostic, not an isolation measure: an inner-product
# decoder lets a hub that loses ties shrink in norm, which can lower cd and
# the affinity-type measures together. neg_cos and neg_knn ignore the norm.
ISOLATION_MEASURES = [m for m in MEASURES if m != "norm"]


def tie_measure_names(layers) -> List[str]:
    """Tie-probability outcomes (gnn_forecast.tie_outcomes) NEGATED so the
    pilot's convention holds (positive = more isolated): neg_p_partners etc."""
    return [f"neg_{o}" for o in outcome_names(layers)]


def _effective_edits_t(edits, adj_t, mem_t):
    """Edits that actually change the graph at t (the mechanical baseline)."""
    out = []
    for ln, a, b, op in edits:
        if ln not in adj_t or a not in mem_t or b not in mem_t:
            continue
        present = adj_t[ln][a, b] > 0
        if (op == "remove" and present) or (op == "add" and not present):
            out.append((ln, a, b, op))
    return out


def measures(z: torch.Tensor, members: List[int], focal_idx: List[int],
             temperature: float = 0.5, k: int = 10,
             base_centroid: Optional[torch.Tensor] = None) -> Dict[str, np.ndarray]:
    """z: [N, D]. Returns {measure: array[F]}, positive = more isolated
    (except "norm"). cd_fixed_centroid is the distance to base_centroid
    (the baseline members' centroid; defaults to this z's centroid)."""
    mem = torch.as_tensor(members, dtype=torch.long)
    zm = z[mem]
    centroid = zm.mean(0, keepdim=True)
    bc = centroid if base_centroid is None else base_centroid.reshape(1, -1)
    out: Dict[str, List[float]] = {m: [] for m in MEASURES}
    zn = torch.nn.functional.normalize(z, dim=1)
    S = torch.sigmoid((zm @ zm.T) / temperature)
    S.fill_diagonal_(0.0)
    # eigenvector centrality of the decoded member graph (power iteration)
    v = torch.ones(len(members), dtype=z.dtype) / np.sqrt(len(members))
    for _ in range(200):
        v2 = S @ v
        v2 = v2 / torch.linalg.vector_norm(v2)
        if torch.allclose(v2, v, atol=1e-9):
            break
        v = v2
    pos = {int(m): q for q, m in enumerate(members)}
    for f in focal_idx:
        others = mem[mem != f]
        out["cd"].append(float(torch.linalg.vector_norm(z[f] - centroid[0])))
        out["cd_fixed_centroid"].append(float(torch.linalg.vector_norm(z[f] - bc[0])))
        out["norm"].append(float(torch.linalg.vector_norm(z[f])))
        cos = zn[others] @ zn[f]
        out["neg_cos"].append(-float(cos.mean()))
        out["neg_aff"].append(-float((z[others] @ z[f]).mean()))
        kk = min(k, len(others))
        out["neg_knn"].append(-float(torch.topk(cos, kk).values.mean()))
        out["neg_dec_deg"].append(-float(torch.sigmoid((z[others] @ z[f]) / temperature).sum()))
        if f in pos:
            out["neg_dec_eig"].append(-float(v[pos[f]]) * np.sqrt(len(members)))
        else:
            out["neg_dec_eig"].append(np.nan)
    return {m: np.array(vv) for m, vv in out.items()}


def _apply_edits_year(ei_y, ew_y, layer_mask, mem_y, edits, add_w, device):
    """Apply a list of (layer, a, b, op) edits to one year's layer dicts.
    Returns (mod_ei, mod_ew, n_applied)."""
    mod_ei = dict(ei_y); mod_ew = dict(ew_y)
    by_layer: Dict[str, List[Tuple[int, int, str]]] = {}
    for ln, a, b, op in edits:
        by_layer.setdefault(ln, []).append((a, b, op))
    n_applied = 0
    for ln, lst in by_layer.items():
        if not layer_mask.get(ln, False):
            continue
        ei, ew = mod_ei[ln], mod_ew[ln]
        present = _layer_dyads(ei)
        keep = torch.ones(ei.size(1), dtype=torch.bool, device=device)
        adds = []
        for a, b, op in lst:
            if a not in mem_y or b not in mem_y:
                continue
            p = (min(a, b), max(a, b))
            if op == "remove" and p in present:
                keep &= ~dyad_mask(ei, a, b); n_applied += 1
            elif op == "add" and p not in present:
                adds.append(p); present.add(p); n_applied += 1
        ei, ew = ei[:, keep], ew[keep]
        if adds:
            src = [a for a, b in adds] + [b for a, b in adds]
            tgt = [b for a, b in adds] + [a for a, b in adds]
            ei = torch.cat([ei, torch.tensor([src, tgt], dtype=torch.long, device=device)], 1)
            ew = torch.cat([ew, torch.full((len(src),), float(add_w[ln]), device=device)])
        mod_ei[ln], mod_ew[ln] = ei, ew
    return mod_ei, mod_ew, n_applied


def run_pilot_scenarios(
    encoder: HeterogeneousEncoder,
    gru: EmbeddingGRU,
    dataset: MultiplexTemporalDataset,
    features_by_year: Dict[int, torch.Tensor],
    scenarios: List[dict],
    focal_ccodes: Sequence[int],
    seq_len: int,
    window_i: int = 4,
    horizons: Sequence[int] = (0, 1, 5, 10),
    device: Optional[torch.device] = None,
    tie_outcomes: bool = True,
    tie_cache: Optional[dict] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """scenarios: dicts with keys label, focal_ccode, kind, layer, q, draw,
    edits (list of (layer, a_idx, b_idx, op), defined at t), and optionally
    mask_edits: the edits whose dyads are dropped from both arms of the tie
    outcomes (default: edits). Set-level interactions use it so that a single
    tie and its set are scored on the same untouched partners.
    tie_cache: optional dict reused across calls with the same models and
    data; holds the calibrations and the heuristic model so repeated calls
    (greedy set search) do not refit them. Put out-of-sample calibrations
    (tie_outcomes.fit_oos_calibrations) under "oos_cals"; without them the
    legacy in-sample calibration is used with a warning.

    Returns (deltas, baseline). deltas: one row per scenario x horizon x
    measured focal x measure, with delta (cf - base) and n_edits_applied at t.
    Tie measures (neg_p_partners, ...; positive = more isolated) are
    SPILLOVER only (audit fix): the scenario's toggled dyads are dropped from
    both arms (excluded from partner/major means, zeroed in P). Calibration
    is year-t at h = 0 and walk-forward per horizon for h > 0. delta_heur is
    the heuristic tie model's spillover (NaN at h = 0); excess_heur = delta -
    delta_heur. n_partners_left counts the focal state's untouched t-1
    partners (p_partners is NaN when it is 0).
    """
    device = device or torch.device("cpu")
    encoder = encoder.to(device).eval(); gru = gru.to(device).eval()
    years = list(dataset.years); t = years[-1]
    gru_years = years[-seq_len:]
    if window_i > seq_len - 1:
        raise ValueError("window_i exceeds the GRU window")
    pert_years = [y for y in gru_years if y >= t - window_i]
    focal = [c for c in focal_ccodes if c in dataset.ccode_to_idx]
    fidx = [dataset.ccode_to_idx[c] for c in focal]
    members_t = sorted(member_indices(dataset, t))
    H = max(max(horizons), 1)

    base_emb = encode_history(encoder, dataset, features_by_year, device=device)
    base_win = torch.stack([base_emb[y] for y in gru_years], 0)
    base_roll = rollout_batched(gru, base_win.unsqueeze(0).to(device), H)[0].cpu()

    def z_at(win, roll, h):
        return win[-1] if h == 0 else roll[h - 1]

    memt = torch.as_tensor(members_t, dtype=torch.long)
    bcen = {h: z_at(base_win, base_roll, h)[memt].mean(0) for h in horizons}
    base_m = {h: measures(z_at(base_win, base_roll, h), members_t, fidx) for h in horizons}
    brows = []
    for h in horizons:
        zb = z_at(base_win, base_roll, h)
        allm = measures(zb, members_t, members_t)
        for q, f in enumerate(focal):
            for m in MEASURES:
                vals = allm[m]
                brows.append({"horizon": h, "focal_ccode": f, "measure": m,
                              "value": float(base_m[h][m][q]),
                              "member_sd": float(np.nanstd(vals, ddof=1)),
                              "pctile_among_members": float((vals <= base_m[h][m][q]).mean() * 100)})
    tie = None
    if tie_outcomes:
        hpos = [h for h in horizons if h > 0]
        cache = tie_cache if tie_cache is not None else {}
        if "cals" not in cache:
            cache["cals"] = {0: fit_calibration(base_win[-1], dataset, members_t)}
        cals = cache["cals"]
        need = [h for h in hpos if h not in cals]
        if need and "oos_cals" in cache:
            # GPT audit fix: out-of-sample calibrations (models refit at
            # earlier origins), mapped onto this model's baseline score scale
            miss = [h for h in need if h not in cache["oos_cals"]]
            if miss:
                raise ValueError(f"oos_cals lack horizons {miss}")
            cals.update(rescale_calibrations({h: cache["oos_cals"][h] for h in need},
                                             base_roll, members_t))
        elif need:
            import warnings
            warnings.warn("no oos_cals in tie_cache: using the legacy in-sample walk-forward "
                          "calibration (final models reused)", RuntimeWarning)
            cals.update(fit_horizon_calibrations({y: e.cpu() for y, e in base_emb.items()},
                                                 gru.cpu(), dataset, need, seq_len=seq_len))
            gru.to(device)
        cal_t = cals[0]
        spec = build_spec(dataset, fidx, cal_t)
        spec_all = build_spec(dataset, members_t, cal_t)
        tnames = outcome_names(spec.layers)
        adj_t = layer_adjacency(dataset, t)
        if hpos and not set(hpos) <= set(cache.get("hm_h", ())):
            cache["hm"] = HeuristicTieModel(dataset, hpos); cache["hm_h"] = tuple(hpos)
        hm = cache.get("hm") if hpos else None
        bP = {h: prob_matrices(z_at(base_win, base_roll, h), cals[h], members_t, spec.focal_pos)
              for h in horizons}
        bH = dict(zip(hpos, predict_many(hm, adj_t, hpos))) if hm else {}
        for h in horizons:
            Pa, La = prob_matrices(z_at(base_win, base_roll, h), cals[h], members_t, spec_all.focal_pos)
            oa = outcomes_from_P(Pa, La, spec_all)
            ob = outcomes_from_P(*bP[h], spec)
            for o in tnames:
                vals = -oa[o].numpy()
                for q, f in enumerate(focal):
                    v = -float(ob[o][q])
                    brows.append({"horizon": h, "focal_ccode": f, "measure": f"neg_{o}",
                                  "value": v, "member_sd": float(np.nanstd(vals, ddof=1)),
                                  "pctile_among_members": float((vals[~np.isnan(vals)] <= v).mean() * 100)})
        tie = dict(cals=cals, spec=spec, names=tnames, adj_t=adj_t, hm=hm, bP=bP, bH=bH,
                   mem_t=set(members_t))
    ei_y = {y: {k: v.to(device) for k, v in dataset.snapshots[y].edge_indices.items()}
            for y in pert_years}
    ew_y = {y: {k: v.to(device) for k, v in dataset.snapshots[y].edge_weights.items()}
            for y in pert_years}
    mem_y = {y: set(member_indices(dataset, y)) for y in pert_years}
    add_w = {y: {ln: (float(ew_y[y][ln].median()) if ew_y[y][ln].numel() else 1.0)
                 for ln in dataset.layer_names} for y in pert_years}

    rows = []
    for sc in scenarios:
        win = base_win.clone()
        n_at_t = 0
        applied: Dict[int, int] = {}
        for y in pert_years:
            snap = dataset.snapshots[y]
            mei, mew, n_app = _apply_edits_year(ei_y[y], ew_y[y], snap.layer_mask, mem_y[y],
                                                sc["edits"], add_w[y], device)
            if y == t:
                n_at_t = n_app
            applied[y] = n_app
            if n_app == 0:
                continue
            with torch.no_grad():
                win[gru_years.index(y)] = encoder(features_by_year[y].to(device), mei, mew,
                                                  dict(snap.layer_mask)).detach().cpu()
        roll = rollout_batched(gru, win.unsqueeze(0).to(device), H)[0].cpu()
        if tie is not None:
            T = tie
            eff = _effective_edits_t(sc["edits"], T["adj_t"], T["mem_t"])
            mk = sc.get("mask_edits", sc["edits"])
            ex = toggled_partner_mask(mk, T["spec"], fidx)
            dr = toggled_dyad_mask(mk, T["spec"])
            n_left = (T["spec"].partners & ~ex).sum(-1).tolist()
            adj_cf = apply_edits_adj(T["adj_t"], eff)
            hpos = sorted(T["bH"])
            Hcf = dict(zip(hpos, predict_many(T["hm"], adj_cf, hpos))) if hpos else {}
        for h in horizons:
            if tie is not None:
                Pb, Lb = T["bP"][h]
                ob = outcomes_from_P(Pb, Lb, T["spec"], exclude=ex, drop=dr)
                oc = outcomes_from_P(*prob_matrices(z_at(win, roll, h), T["cals"][h], members_t,
                                                    T["spec"].focal_pos), T["spec"],
                                     exclude=ex, drop=dr)
                if h in T["bH"]:
                    hb = outcomes_from_P(T["bH"][h], {}, T["spec"], exclude=ex, drop=dr)
                    hc = outcomes_from_P(Hcf[h], {}, T["spec"], exclude=ex, drop=dr)
                for q, f in enumerate(focal):
                    for o in T["names"]:
                        d_ = -float(oc[o][q] - ob[o][q])
                        # heuristic sees only the graph at t: comparable at i = 0 only
                        dh = (-float(hc[o][q] - hb[o][q]) if (h in T["bH"] and window_i == 0)
                              else np.nan)
                        rows.append({
                            "label": sc["label"], "edited_focal": sc["focal_ccode"], "i": window_i,
                            "kind": sc["kind"], "layer": sc.get("layer", "all"),
                            "q": sc.get("q", np.nan), "draw": sc.get("draw", 0),
                            "n_edits": len(sc["edits"]), "n_edits_applied_t": n_at_t,
                            "n_edits_applied_by_year": " ".join(f"{y}:{n}" for y, n in applied.items()),
                            "horizon": h, "focal_ccode": f, "measure": f"neg_{o}",
                            "base": -float(ob[o][q]), "delta": d_, "delta_heur": dh,
                            "excess_heur": d_ - dh, "n_partners_left": int(n_left[q]),
                        })
            cm = measures(z_at(win, roll, h), members_t, fidx, base_centroid=bcen[h])
            for q, f in enumerate(focal):
                for m in MEASURES:
                    rows.append({
                        "label": sc["label"], "edited_focal": sc["focal_ccode"], "i": window_i,
                        "kind": sc["kind"], "layer": sc.get("layer", "all"),
                        "q": sc.get("q", np.nan), "draw": sc.get("draw", 0),
                        "n_edits": len(sc["edits"]), "n_edits_applied_t": n_at_t,
                        "n_edits_applied_by_year": " ".join(f"{y}:{n}" for y, n in applied.items()),
                        "horizon": h, "focal_ccode": f, "measure": m,
                        "base": float(base_m[h][m][q]), "delta": float(cm[m][q] - base_m[h][m][q]),
                    })
    return pd.DataFrame(rows), pd.DataFrame(brows)


def build_pilot_scenarios(dataset: MultiplexTemporalDataset, focal_ccodes: Sequence[int],
                          fractions=(0.1, 0.25, 0.5, 0.75, 1.0), n_draws: int = 10,
                          add_counts=(5, 10, 25, 50), n_single_add: int = 50,
                          seed: int = SEED) -> List[dict]:
    """Bulk and dose-response edits on each focal state's own ties at t."""
    rng = np.random.default_rng(seed)
    t = dataset.years[-1]; snap = dataset.snapshots[t]
    members = sorted(member_indices(dataset, t)); mem_set = set(members)
    layers = [ln for ln in dataset.layer_names if snap.layer_mask.get(ln, False)]
    dy = {ln: _layer_dyads(snap.edge_indices[ln]) for ln in layers}
    deg_all = {m: 0 for m in members}
    for ln in layers:
        for a, b in dy[ln]:
            if a in deg_all: deg_all[a] += 1
            if b in deg_all: deg_all[b] += 1
    hubs = sorted(members, key=lambda m: -deg_all[m])
    out: List[dict] = []
    for fc in focal_ccodes:
        if fc not in dataset.ccode_to_idx:
            continue
        f = dataset.ccode_to_idx[fc]
        own = {ln: sorted(p for p in dy[ln] if f in p and p[0] in mem_set and p[1] in mem_set)
               for ln in layers}
        non = {ln: [x for x in members if x != f and (min(f, x), max(f, x)) not in dy[ln]]
               for ln in layers}
        allown = [(ln, a, b) for ln in layers for (a, b) in own[ln]]
        # remove_all removes every own tie present in ANY of the last 5 years
        # (t-4..t), so ties that lapsed before t are also gone in earlier
        # window years; absent ties are no-ops in a given year.
        own_win = {ln: set(own[ln]) for ln in layers}
        for y in dataset.years[-5:]:
            sn = dataset.snapshots[y]
            for ln in layers:
                if sn.layer_mask.get(ln, False):
                    own_win[ln] |= {p for p in _layer_dyads(sn.edge_indices[ln]) if f in p}
        own_win = {ln: sorted(v) for ln, v in own_win.items()}
        # 1. remove all ties, per layer and in every layer
        for ln in layers:
            if own_win[ln]:
                out.append({"label": f"{fc}_remove_all_{ln}", "focal_ccode": fc,
                            "kind": "remove_all", "layer": ln, "q": 1.0,
                            "edits": [(ln, a, b, "remove") for a, b in own_win[ln]]})
        out.append({"label": f"{fc}_remove_all_layers", "focal_ccode": fc, "kind": "remove_all",
                    "layer": "all", "q": 1.0,
                    "edits": [(ln, a, b, "remove") for ln in layers for a, b in own_win[ln]]})
        # 2. dose response: remove fraction q of own ties (all layers pooled)
        for q in fractions:
            draws = 1 if q >= 1.0 else n_draws
            for d in range(draws):
                k = int(round(q * len(allown)))
                if k == 0:
                    continue   # too few own ties for this dose
                pick = rng.choice(len(allown), size=k, replace=False)
                out.append({"label": f"{fc}_remove_q{q}_d{d}", "focal_ccode": fc,
                            "kind": "remove_frac", "layer": "all", "q": q, "draw": d,
                            "edits": [(allown[p][0], allown[p][1], allown[p][2], "remove")
                                      for p in pick]})
        # 3. add n random new ties (layer chosen per tie, uniformly among layers)
        n_possible = sum(len(non[ln]) for ln in layers)
        for n_add in add_counts:
            if n_add > n_possible:
                continue
            for d in range(n_draws):
                edits = []
                seen = set()
                while len(edits) < n_add:
                    ln = layers[rng.integers(len(layers))]
                    if not non[ln]:
                        continue
                    x = non[ln][rng.integers(len(non[ln]))]
                    if (ln, x) in seen:
                        continue
                    seen.add((ln, x)); edits.append((ln, f, x, "add"))
                out.append({"label": f"{fc}_add_random_n{n_add}_d{d}", "focal_ccode": fc,
                            "kind": "add_random", "layer": "all", "q": n_add, "draw": d,
                            "edits": edits})
        # 3b. single-tie unit used by the ranking: every own tie removed alone,
        #     and a seeded sample of single new own ties
        for ln, a, b in allown:
            out.append({"label": f"{fc}_remove_single_{ln}_{a}_{b}", "focal_ccode": fc,
                        "kind": "remove_single", "layer": ln, "q": 1,
                        "edits": [(ln, a, b, "remove")]})
        pool = [(ln, x) for ln in layers for x in non[ln]]
        if pool:
            for q_ in rng.choice(len(pool), size=min(n_single_add, len(pool)), replace=False):
                ln, x = pool[int(q_)]
                out.append({"label": f"{fc}_add_single_{ln}_{x}", "focal_ccode": fc,
                            "kind": "add_single", "layer": ln, "q": 1,
                            "edits": [(ln, f, x, "add")]})
        # 5. BYSTANDER edits (redesign part 2): ties that do not touch f, so
        #    they have no mechanical effect on f's own dyads. Effects on f are
        #    the model's indirect structure; the indirect-effects
        #    simulation check tests whether that structure is real.
        fid_all = {dataset.ccode_to_idx[c] for c in focal_ccodes if c in dataset.ccode_to_idx}
        partners = {x for ln in layers for p_ in own[ln] for x in p_ if x != f}
        # audit fix: closure is sampled like the other bystander pools (at
        # most 50 ties per draw) and never touches another focal state, so
        # pool size does not drive the comparison
        clos = [(ln, a, b) for ln in layers for (a, b) in dy[ln]
                if a in partners and b in partners and not ({a, b} & fid_all)
                and a in mem_set and b in mem_set]
        two = [(ln, a, b) for ln in layers for (a, b) in dy[ln]
               if (a in partners) != (b in partners) and f not in (a, b)
               and not ({a, b} & fid_all) and a in mem_set and b in mem_set]
        far = [(ln, a, b) for ln in layers for (a, b) in dy[ln]
               if a not in partners and b not in partners and not ({a, b} & fid_all)
               and a in mem_set and b in mem_set]
        for kind, pool_ in (("bystander_closure", clos), ("bystander_two_step", two),
                            ("bystander_far", far)):
            k = min(50, len(pool_))
            for d in range(n_draws if k else 0):
                pick = rng.choice(len(pool_), size=k, replace=False)
                out.append({"label": f"{fc}_{kind}_d{d}", "focal_ccode": fc, "kind": kind,
                            "layer": "all", "q": k, "draw": d,
                            "edits": [(pool_[j][0], pool_[j][1], pool_[j][2], "remove") for j in pick]})
        # 4. add ties to the n highest-degree members, in every layer where absent
        for n_add in add_counts:
            tgt = [h for h in hubs if h != f][:n_add]
            edits = [(ln, f, x, "add") for ln in layers for x in tgt
                     if (min(f, x), max(f, x)) not in dy[ln]]
            out.append({"label": f"{fc}_add_hubs_n{n_add}", "focal_ccode": fc,
                        "kind": "add_hubs", "layer": "all", "q": n_add, "edits": edits})
    return out
