# world/grid_assign.py
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence, Optional, Dict, List
import numpy as np
import re

from utils.embedding import embed


def _unit(x: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(x) + 1e-9
    return x / n


def _dirichlet_blend(weights: np.ndarray, kappa: float, rng: np.random.Generator) -> np.ndarray:
    alpha = np.maximum(kappa * weights, 1e-3)
    w = rng.dirichlet(alpha)
    return w / (w.sum() + 1e-9)


def _target_vector(v_corners: list[np.ndarray], u: float, v: float, rng: np.random.Generator, *, kappa: float, jitter: float) -> np.ndarray:
    w_tl = (1 - u) * (1 - v)
    w_tr = u * (1 - v)
    w_bl = (1 - u) * v
    w_br = u * v
    base = np.array([w_tl, w_tr, w_bl, w_br], dtype=np.float32)
    base = base / (base.sum() + 1e-9)
    w = _dirichlet_blend(base, kappa=kappa, rng=rng)
    t = w[0] * v_corners[0] + w[1] * v_corners[1] + w[2] * v_corners[2] + w[3] * v_corners[3]
    t = _unit(t)
    if jitter > 0.0:
        g = rng.normal(0.0, 1.0, size=t.shape)
        g = g - t * (t @ g)
        t = _unit(t + jitter * g)
    return t


def _softmax_sample(scores: np.ndarray, temperature: float, rng: np.random.Generator) -> int:
    s = scores / max(temperature, 1e-8)
    s = s - s.max()
    p = np.exp(s)
    p = p / (p.sum() + 1e-12)
    return int(rng.choice(len(scores), p=p))


def _mmr_penalize(sim: np.ndarray, cand_vecs: np.ndarray, chosen_vecs: list[np.ndarray], lam: float) -> np.ndarray:
    if not chosen_vecs:
        return sim
    C = np.stack([_unit(v) for v in chosen_vecs], axis=0)
    rep = cand_vecs @ C.T
    rep = rep.max(axis=1)
    return lam * sim - (1.0 - lam) * rep


_WORD_RE = re.compile(r"[a-z]+")


def _tokens(s: str) -> list[str]:
    return _WORD_RE.findall(s.lower())


def _label_ok(s: str, *, max_len: int = 15) -> bool:
    return ("-" not in s) and (" " not in s) and (len(s) <= max_len)


_AGENT_SUFFIX = ("er", "or", "ist", "ian", "ant", "ent")
_GENERIC_BAN = {
    "product", "member", "share", "total", "item", "unit", "amount", "portion", "component",
    "device", "implement", "object", "thing", "system", "region", "sector", "area", "part", "material",
    "color", "colour", "rock", "steel", "metal", "plastic", "water", "liquid", "gas", "earth", "ground", "soil",
    "poster", "permit", "style", "crown", "picture", "face", "master", "driver", "carrier", "member", "product",
    "asia", "china", "guinea", "ipod", "morgan", "cocaine", "stocks",
}


def _term_allowed(t: str, *, max_len: int = 15) -> bool:
    if not _label_ok(t, max_len=max_len):
        return False
    if not re.fullmatch(r"[a-z]+", t):
        return False
    if t in _GENERIC_BAN:
        return False
    if any(t.endswith(sfx) for sfx in _AGENT_SUFFIX):
        return False
    return True


@dataclass(frozen=True)
class GridPlan:
    strings: list[list[str]]  # 3x3 labels
    vectors: list[list[list[float]]]  # 3x3 embedding vectors


def assign_3x3_concepts(
        top_left: str,
        top_right: str,
        bottom_left: str,
        *,
        dataset_terms: Sequence[str],
        dataset_vecs: Optional[np.ndarray] = None,
        seed: int = 42,
        kappa: float = 80.0,
        jitter: float = 0.04,
        topk: int = 50,
        temperature: float = 0.5,
        mmr_lambda: float = 0.8,
        enforce_local_uniqueness: bool = True,
        corner_pool_factor: float = 1.0,
        corner_mix_alpha: float = 0.7,
        token_uniqueness_radius: int = 1,
) -> GridPlan:
    rng = np.random.default_rng(seed)

    if dataset_vecs is None:
        M = np.stack([_unit(embed(t)) for t in dataset_terms], axis=0)
    else:
        M = dataset_vecs

    term_to_idx: Dict[str, int] = {t: i for i, t in enumerate(dataset_terms)}

    v_tl = _unit(embed(top_left))
    v_tr = _unit(embed(top_right))
    v_bl = _unit(embed(bottom_left))
    v_br = _unit(embed("meadow plain"))  # fixed bottom-right anchor
    corners = [v_tl, v_tr, v_bl, v_br]

    S_tl = M @ v_tl
    S_tr = M @ v_tr
    S_bl = M @ v_bl
    S_br = M @ v_br

    H, W = 3, 3
    labels: List[List[str]] = [["" for _ in range(W)] for __ in range(H)]
    vecs: List[List[List[float]]] = [[[0.0] for _ in range(W)] for __ in range(H)]

    def _neighbors_rc(r: int, c: int, radius: int = 1):
        for rr in range(max(0, r - radius), min(H, r + radius + 1)):
            for cc in range(max(0, c - radius), min(W, c + radius + 1)):
                if rr == r and cc == c:
                    continue
                yield rr, cc

    def _token_used_nearby(tok: str, rr: int, cc: int, radius: int) -> bool:
        if radius <= 0:
            return False
        for r2 in range(max(0, rr - radius), min(H, rr + radius + 1)):
            for c2 in range(max(0, cc - radius), min(W, cc + radius + 1)):
                if labels[r2][c2]:
                    if tok in _tokens(labels[r2][c2]):
                        return True
        return False

    def _clean_pool(cands: list[str], rr: int, cc: int) -> list[str]:
        out: list[str] = []
        for t in cands:
            if not _term_allowed(t):
                continue
            toks = _tokens(t)
            if any(_token_used_nearby(tok, rr, cc, token_uniqueness_radius) for tok in toks):
                continue
            out.append(t)
        return out

    # fix corners
    labels[0][0], labels[0][2], labels[2][0], labels[2][2] = top_left, top_right, bottom_left, "Meadowplain"
    vecs[0][0], vecs[0][2], vecs[2][0], vecs[2][2] = v_tl.tolist(), v_tr.tolist(), v_bl.tolist(), v_br.tolist()

    kpc = max(10, int(topk * corner_pool_factor))

    for r in range(H):
        for c in range(W):
            if labels[r][c]:
                continue  # skip fixed corners

            u, v = c / (W - 1), r / (H - 1)

            tvec = _target_vector(corners, u, v, rng, kappa=kappa, jitter=jitter)
            vecs[r][c] = tvec.tolist()

            w_tl = (1 - u) * (1 - v)
            w_tr = u * (1 - v)
            w_bl = (1 - u) * v
            w_br = u * v
            w = np.array([w_tl, w_tr, w_bl, w_br], dtype=np.float32)
            w /= w.sum() + 1e-9

            corner_score = w[0] * S_tl + w[1] * S_tr + w[2] * S_bl + w[3] * S_br

            idx_tl = np.argpartition(-S_tl, kpc)[:kpc]
            idx_tr = np.argpartition(-S_tr, kpc)[:kpc]
            idx_bl = np.argpartition(-S_bl, kpc)[:kpc]
            idx_br = np.argpartition(-S_br, kpc)[:kpc]
            union_idx = np.unique(np.concatenate([idx_tl, idx_tr, idx_bl, idx_br]))

            t_score = M @ tvec
            combo = corner_mix_alpha * corner_score + (1.0 - corner_mix_alpha) * t_score

            order = np.argsort(-combo[union_idx])
            cand_idx = union_idx[order][:max(topk, 50)]
            cand_terms = [dataset_terms[i] for i in cand_idx]
            cand_vecs = M[cand_idx]

            if enforce_local_uniqueness and mmr_lambda < 1.0:
                local_vecs: list[np.ndarray] = []
                for rr, cc in _neighbors_rc(r, c, radius=1):
                    if labels[rr][cc]:
                        local_vecs.append(_unit(embed(labels[rr][cc])))
                if local_vecs:
                    sims_top = combo[cand_idx]
                    sims_adj = _mmr_penalize(sims_top, cand_vecs, local_vecs, lam=mmr_lambda)
                    order2 = np.argsort(-sims_adj)
                    cand_idx = cand_idx[order2]
                    cand_terms = [dataset_terms[i] for i in cand_idx]
                    cand_vecs = cand_vecs[order2]

            pool = _clean_pool(cand_terms[:max(5, min(topk, len(cand_terms)))], r, c)
            if not pool:
                pool = _clean_pool(cand_terms, r, c)
            if not pool:
                corner_idx = int(np.argmax(w))
                S_corner = [S_tl, S_tr, S_bl, S_br][corner_idx]
                order_corner = np.argsort(-S_corner)
                for i in order_corner:
                    t = dataset_terms[i]
                    if _term_allowed(t) and not any(_token_used_nearby(tok, r, c, token_uniqueness_radius) for tok in _tokens(t)):
                        pool = [t]
                        break
                if not pool:
                    pool = ["plain"]

            pool_idx = [term_to_idx[x] for x in pool if x in term_to_idx]
            if not pool_idx:
                final_label = pool[0]
            else:
                pool_scores = combo[pool_idx]
                pick_i = _softmax_sample(pool_scores, temperature=temperature, rng=rng)
                final_label = pool[pick_i]

            final_label = final_label.replace("-", "").strip()
            if not _term_allowed(final_label):
                repl = None
                for t in pool:
                    if _term_allowed(t):
                        repl = t
                        break
                final_label = repl or "plain"

            labels[r][c] = final_label

    return GridPlan(strings=labels, vectors=vecs)
