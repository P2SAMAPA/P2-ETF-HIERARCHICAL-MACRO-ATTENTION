"""
model.py  —  hierarchical mixed-frequency attention (JAX).

For each day t and each ETF i:
  daily layer     v[l, i] = MLP(daily features of day l)          l = the last LOOKBACK days (vol-scaled return, its cross-sectional demeaned version, its absolute value)
  macro layer     m[k]    = MLP(token k) + position embedding      k = the monthly tokens (current month-to-date ... 12 months back)
  hierarchical    query = current month's token, keys = all monthly tokens  ->  monthly weights a[k] (softmax over the tokens that exist);
  cross-attention the weights are PROJECTED ONTO THE DAILY GRID (each day inherits its month's weight, spread over that month's days) and re-weight the daily values:
                  ctx[i] = sum_l w[l] v[l, i] , w = membership @ a
  head            y_hat[i] = MLP([ctx[i], mean of the last RECENCY_DAYS v[., i], ETF embedding, macro summary])
Modes (the paper's own controls, plus the plain baseline):
  hier           the model above
  flat           NO attention (every day weighted equally) but the SAME macro summary goes into the head   ("a model with the same macro representation")
  fast           no macro information at all
  hier_shuffled  the hier model, but each day's macro tokens/summary are those of a random EARLIER day (the paper's shuffled-macro control)
Predictions use only the window ending at day t and the macro tokens of day t (tested).
"""

import numpy as np
import jax
import jax.numpy as jnp
from scipy.stats import rankdata

import config
import macro as MC

MODES = ("hier", "flat", "fast", "hier_shuffled")
FF = 3                                                           # daily features per ETF-day


# ---------------------------------------------------------------------------
# Data assembly
# ---------------------------------------------------------------------------
class Data:
    """Everything the network needs for a panel, assembled per batch of days."""

    def __init__(self, panel, macro_pack, seed=0):
        self.panel = panel
        self.n, self.E = panel["Z"].shape
        ok = panel["zmask"] & panel["valid"]
        Z = np.clip(np.where(ok, panel["Z"], 0.0), -5, 5)
        cnt = np.maximum(ok.sum(axis=1, keepdims=True), 1)
        mean = (Z * ok).sum(axis=1, keepdims=True) / cnt
        self.F = np.stack([Z, np.where(ok, Z - mean, 0.0), np.abs(Z)], axis=2).astype(np.float32)         # (n, E, 3)
        self.ok = ok
        self.y = np.nan_to_num(np.clip(panel["y"], -config.Y_CLIP, config.Y_CLIP)).astype(np.float32)
        self.yok = (np.isfinite(panel["y"]) & panel["valid"]).astype(np.float32)
        self.mp = macro_pack
        self.has_macro = macro_pack is not None
        K, Fm = config.N_MONTHS, (macro_pack["n_features"] if macro_pack else 1)
        self.K, self.Fm = K, Fm
        self.Fs = macro_pack["n_summary"] if macro_pack else 1
        rng = np.random.default_rng(seed)
        first = macro_pack["first_ok"] if macro_pack else 0
        self.shuf = np.array([rng.integers(first, t + 1) if t > first else t for t in range(self.n)])            # a random EARLIER day for every day (the shuffled-macro control)
        self._memb = {}

    def memb(self, t):
        m = self._memb.get(t)
        if m is None:
            Ls = len(MC.lookback_idx(t, config.LOOKBACK, config.STRIDE))
            m = MC.membership(self.mp["month_id"], t, config.LOOKBACK, self.K, config.STRIDE) if self.has_macro else np.full((Ls, self.K), 1.0 / Ls, np.float32)
            self._memb[t] = m
        return m

    def batch(self, days, shuffled=False):
        days = np.asarray(days)
        B = len(days)
        off = np.arange(0, config.LOOKBACK, config.STRIDE)[::-1]                  # every STRIDE-th day of the long lookback, ending at day t
        idx = days[:, None] - off[None, :]                                        # (B, Ls)
        valid = idx >= 0
        Xw = self.F[np.maximum(idx, 0)] * valid[:, :, None, None]                 # (B, Ls, E, 3)
        ridx = days[:, None] + np.arange(-config.RECENCY_DAYS + 1, 1)[None, :]    # the last RECENCY_DAYS days at full daily resolution
        Xr = self.F[np.maximum(ridx, 0)] * (ridx >= 0)[:, :, None, None]
        md = self.shuf[days] if shuffled else days
        if self.has_macro:
            tok, msk, summ = self.mp["tokens"][md], self.mp["mask"][md], self.mp["summary"][md]
        else:
            tok = np.zeros((B, self.K, self.Fm), np.float32); msk = np.zeros((B, self.K), np.float32); summ = np.zeros((B, self.Fs), np.float32)
        memb = np.stack([self.memb(int(t)) for t in days])                         # (B, L, K): the day -> month grid is calendar-based, never shuffled
        return {"Xw": Xw.astype(np.float32), "Xr": Xr.astype(np.float32), "memb": memb, "tok": tok, "mask": msk, "summ": summ, "y": self.y[days], "yok": self.yok[days]}


# ---------------------------------------------------------------------------
# Network
# ---------------------------------------------------------------------------
def _lin(key, i, o, scale=1.0):
    return jax.random.normal(key, (i, o)) * (scale / np.sqrt(i)), jnp.zeros(o)


def init_params(E, Fm, Fs, seed=0):
    d, h, de = config.D_MODEL, config.HIDDEN, config.D_EMB
    k = jax.random.split(jax.random.PRNGKey(seed), 12)
    p = {}
    p["d1"], p["db1"] = _lin(k[0], FF, d); p["d2"], p["db2"] = _lin(k[1], d, d)
    p["t1"], p["tb1"] = _lin(k[2], Fm, d); p["t2"], p["tb2"] = _lin(k[3], d, d)
    p["pos"] = jax.random.normal(k[4], (config.N_MONTHS, d)) * 0.1
    p["wq"], _ = _lin(k[5], d, d); p["wk"], _ = _lin(k[6], d, d)
    p["s1"], p["sb1"] = _lin(k[7], Fs, d)
    p["emb"] = jax.random.normal(k[8], (E, de)) * 0.1
    p["h1"], p["hb1"] = _lin(k[9], 3 * d + de, h); p["h2"], p["hb2"] = _lin(k[10], h, 1, scale=0.1)
    p["wb"] = jax.random.normal(k[11], (de, d)) * 0.1                                              # low-rank ETF x macro interaction: each ETF's own loadings on the macro summary
    return p


def forward(p, b, mode, key=None, train=False):
    """-> (y_hat (B, E), attention a (B, K))"""
    Xw, memb, tok, mask, summ = b["Xw"], b["memb"], b["tok"], b["mask"], b["summ"]
    B, L, E, _ = Xw.shape
    v = jnp.tanh(Xw @ p["d1"] + p["db1"]) @ p["d2"] + p["db2"]                                  # (B, L, E, d) daily embeddings
    d = v.shape[-1]
    m = jnp.tanh(tok @ p["t1"] + p["tb1"]) @ p["t2"] + p["tb2"] + p["pos"][None]               # (B, K, d) macro tokens
    macro_on = mode in ("hier", "flat", "hier_shuffled")
    if mode in ("hier", "hier_shuffled"):
        q = m[:, -1] @ p["wq"]                                                                  # query: the CURRENT month's token
        keys = m @ p["wk"]
        sc = jnp.einsum("bd,bkd->bk", q, keys) / jnp.sqrt(float(d))
        sc = jnp.where(mask > 0, sc, -1e9)
        a = jax.nn.softmax(sc, axis=-1) * (mask.sum(axis=1, keepdims=True) > 0)
        w = jnp.einsum("blk,bk->bl", memb, a)                                                   # monthly weights projected onto the daily grid
        w = w / jnp.maximum(w.sum(axis=1, keepdims=True), 1e-9)
    else:
        a = jnp.zeros((B, config.N_MONTHS))
        w = jnp.ones((B, L)) / L                                                                # uniform over days: no attention
    ctx = jnp.einsum("bl,blEd->bEd", w, v)
    vr = jnp.tanh(b["Xr"] @ p["d1"] + p["db1"]) @ p["d2"] + p["db2"]                            # the last RECENCY_DAYS days at FULL daily resolution
    rec = vr.mean(axis=1)                                                                       # (B, E, d)
    ms = jnp.tanh(summ @ p["s1"] + p["sb1"]) if macro_on else jnp.zeros((B, d))
    emb = jnp.broadcast_to(p["emb"][None], (B, E, p["emb"].shape[1]))
    z = jnp.concatenate([ctx, rec, emb, jnp.broadcast_to(ms[:, None, :], (B, E, d))], axis=-1)
    hdn = jnp.tanh(z @ p["h1"] + p["hb1"])
    if train and key is not None and config.DROPOUT > 0:
        hdn = hdn * (jax.random.bernoulli(key, 1 - config.DROPOUT, hdn.shape) / (1 - config.DROPOUT))
    yh = (hdn @ p["h2"] + p["hb2"])[..., 0]
    if macro_on:
        yh = yh + jnp.einsum("bEd,bd->bE", p["emb"][None] @ p["wb"], ms)                         # bilinear: (ETF embedding x W) . macro summary
    return yh, a


def loss_fn(p, b, mode, key):
    yh, _ = forward(p, b, mode, key, True)
    se = ((yh - b["y"]) ** 2) * b["yok"]
    l2 = sum(jnp.sum(v ** 2) for k_, v in p.items() if k_ in ("d1", "d2", "t1", "t2", "wq", "wk", "s1", "h1", "h2", "wb")) * config.WEIGHT_DECAY
    return se.sum() / jnp.maximum(b["yok"].sum(), 1.0) + l2


_FN = {}


def _train_step(mode):
    if mode in _FN:
        return _FN[mode]

    @jax.jit
    def step(p, opt, lr, b, key):
        l, g = jax.value_and_grad(loss_fn)(p, b, mode, key)
        gn = jnp.sqrt(sum(jnp.sum(x ** 2) for x in jax.tree_util.tree_leaves(g)))
        g = jax.tree_util.tree_map(lambda x: x * jnp.minimum(1.0, config.GRAD_CLIP / (gn + 1e-9)), g)
        t = opt["t"] + 1.0
        mm = jax.tree_util.tree_map(lambda a_, b_: 0.9 * a_ + 0.1 * b_, opt["m"], g)
        vv = jax.tree_util.tree_map(lambda a_, b_: 0.999 * a_ + 0.001 * b_ ** 2, opt["v"], g)
        upd = jax.tree_util.tree_map(lambda a_, b_: (a_ / (1 - 0.9 ** t)) / (jnp.sqrt(b_ / (1 - 0.999 ** t)) + 1e-8), mm, vv)
        p = jax.tree_util.tree_map(lambda x, u: x - lr * u, p, upd)
        return p, {"m": mm, "v": vv, "t": t}, l
    _FN[mode] = step
    return step


_PRED = {}


def _predict_fn(mode):
    if mode not in _PRED:
        _PRED[mode] = jax.jit(lambda p, b: forward(p, b, mode, None, False))
    return _PRED[mode]


def predict(p, data, days, mode, chunk=48):
    """scores (len(days), E) and the monthly attention (len(days), K) for the given days."""
    out, att = [], []
    fn = _predict_fn(mode)
    days = np.asarray(days)
    for i in range(0, len(days), chunk):
        b = data.batch(days[i:i + chunk], shuffled=(mode == "hier_shuffled"))
        yh, a = fn(p, {k: jnp.asarray(v) for k, v in b.items()})
        out.append(np.asarray(yh)); att.append(np.asarray(a))
    return np.concatenate(out), np.concatenate(att)


def daily_ic(score, y, valid):
    out = np.full(score.shape[0], np.nan)
    for i in range(score.shape[0]):
        m = valid[i] & np.isfinite(y[i]) & np.isfinite(score[i])
        if m.sum() >= config.MIN_ETFS_PER_DAY and np.ptp(score[i][m]) > 0:
            a, b = rankdata(score[i][m]), rankdata(y[i][m]); a = a - a.mean(); b = b - b.mean()
            out[i] = (a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum())
    return out


def ic_stats(ic):
    x = ic[np.isfinite(ic)]
    if len(x) < 5 or x.std(ddof=1) == 0:
        return 0.0, 0.0
    return float(x.mean()), float(x.mean() / (x.std(ddof=1) / np.sqrt(len(x))))


def fit(data, hi, mode, steps=None, seed=0, log=None, gate=True):
    """Train on days up to hi - VAL_LEN, early-stop on the held-out IC of the last VAL_LEN days (<= hi), abstain unless the held-out IC has t >= GATE_T.
    Returns (params, info) with params=None when the gate abstains."""
    steps = config.STEPS if steps is None else steps
    shuffled = mode == "hier_shuffled"
    first = max(config.LOOKBACK // 2, (data.mp["first_ok"] + 5) if data.has_macro else 30, 70)
    tr_hi = hi - config.VAL_LEN - 1
    pool = np.arange(first, tr_hi)
    if len(pool) < 200:
        return None, {"abstain": True, "reason": "too little history"}
    val_all = np.arange(hi - config.VAL_LEN + 1, hi)
    half = len(val_all) // 2
    val_sel, val_gate = val_all[:half], val_all[half:]                                  # the checkpoint is chosen on val_sel; ONLY val_gate decides whether the model speaks
    p = init_params(data.E, data.Fm, data.Fs, seed)
    opt = {"m": jax.tree_util.tree_map(jnp.zeros_like, p), "v": jax.tree_util.tree_map(jnp.zeros_like, p), "t": jnp.zeros(())}
    step_fn = _train_step(mode)
    rng = np.random.default_rng(seed); key = jax.random.PRNGKey(seed + 1)
    best_p, best_ic, best_t, hist = None, -9.0, 0.0, []
    for s in range(steps):
        days = rng.choice(pool, size=config.BATCH_DAYS, replace=False)
        b = {k: jnp.asarray(v) for k, v in data.batch(days, shuffled=shuffled).items()}
        key, sub = jax.random.split(key)
        cosine = 0.5 * (1 + np.cos(np.pi * s / max(steps, 1)))
        p, opt, l = step_fn(p, opt, config.LR * (0.1 + 0.9 * cosine), b, sub)
        if (s + 1) % config.EVAL_EVERY == 0 or s + 1 == steps:
            sc, _ = predict(p, data, val_sel, mode)
            ic, t = ic_stats(daily_ic(sc, data.panel["y"][val_sel], data.panel["valid"][val_sel]))
            hist.append((s + 1, ic, t))
            if ic > best_ic:
                best_p, best_ic, best_t = p, ic, t
    sc, _ = predict(best_p, data, val_gate, mode)
    g_ic, g_t = ic_stats(daily_ic(sc, data.panel["y"][val_gate], data.panel["valid"][val_gate]))
    info = {"sel_ic": best_ic, "sel_t": best_t, "gate_ic": g_ic, "gate_t": g_t, "best_val_ic": g_ic, "best_val_t": g_t, "history": hist, "abstain": not (g_ic > 0 and g_t >= config.GATE_T)}
    return (None if (gate and info["abstain"]) else best_p), info


CODE_VERSION = "2026-12-09.2"      # a LITERAL in every module: a file from another release is named by trainer.py
