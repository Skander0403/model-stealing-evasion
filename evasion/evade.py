"""Evasion (targeted adversarial examples, black box).

Service (same as stealing): POST /api/predict body = raw float32 bytes of N x 28x28x1,
pixels 0..255 -> {"data": [[10 probs], ...]}. Quota 1000 images / minute.

Approach (from the course papers):
  1. MAZE / model stealing: query the target on Fashion-MNIST -> soft labels, train an ensemble
     of surrogate CNNs on them (KL loss)                                      [collect, train]
  2. FGSM -> BIM: targeted iterative attack (with momentum) on the surrogate ensemble, using
     the C&W margin loss  max_{j!=t} z_j - z_t  (clamped at -KAPPA) instead of cross-entropy
  3. Transfer + query feedback: every image gets a ladder of L-inf budgets EPS_LEVELS; a binary
     search over that ladder (one target query per image per round) finds the smallest budget
     whose adversarial example the REAL model classifies as the target class      [test, solve]

Commands (run in ~/python/u5/evasion on the VM):
    python evade.py probe [TOKEN]    # activate (token only first time), inspect challenge
    python evade.py collect          # query target on Fashion-MNIST train -> soft labels (resumable)
    python evade.py train            # train surrogate ensemble on soft labels (offline, ~15 min)
    python evade.py augment          # target labels for adversarial points (N_AUG=10000, ~10 min)
    FINETUNE=1 python evade.py train # fine-tune surrogates on them (repeat augment+train 2-3x)
    python evade.py test             # dry run on Fashion-MNIST test images, random targets
                                     #   (uses ~1200 queries, no challenge) -> success rate / eps
    python evade.py solve            # get challenge, attack, submit, print token
  4. Shrink: scale each successful perturbation toward the original (binary search on the
     factor with target queries) -> lands just past the decision boundary = minimal norm
Env: NORM=l2|linf (default l2)  EPS_LEVELS=<ladder, pixel scale 0..255>  START=<index>
     STEPS=60  KAPPA=5  MU=1.0  ROUND=0|1 (round adversarials to integers)  SAFETY=45 (s)
     SHRINK=4 (shrink rounds)
     EPOCHS=8  NMODELS=3  N=300 (test)
"""
import os, sys, json, time, datetime
import numpy as np
import requests

BASE = "http://127.0.0.1:8000"
TASK = "evasion"
QUERIES = 0
NORM = os.environ.get("NORM", "l2")          # l2 (score = low norm of difference) or linf
DEFAULT_LEVELS = {   # eps ladders in pixel scale (0..255); L2 255 = 1.0 in [0,1] scale
    "l2": "64,128,192,256,320,384,512,640,768,1024,1536,2048,3072",
    "linf": "4,8,12,16,24,32,48,64,96,128,255",
}


# ---------------------------------------------------------------- service helpers
def predict(X, chunk=500):
    """quota is 1000 images / minute: on 429 wait and retry"""
    global QUERIES
    X = np.asarray(X, dtype=np.float32).reshape(-1, 28, 28, 1)
    out = []
    for i in range(0, len(X), chunk):
        waited = 0
        while True:
            r = requests.post(BASE + "/api/predict", data=X[i:i + chunk].tobytes(),
                              headers={"Content-Type": "application/octet-stream"}, timeout=300)
            if r.status_code != 429:
                break
            time.sleep(3)
            waited += 3
            if waited > 180:
                raise RuntimeError("quota did not reset within 3 minutes: " + r.text[:200])
        if r.status_code != 200:
            raise RuntimeError(f"predict failed {r.status_code}: {r.text[:300]}")
        QUERIES += len(X[i:i + chunk])
        out.append(np.array(r.json()["data"], dtype=np.float64))
    return np.concatenate(out)


def get_challenge():
    r = requests.get(BASE + f"/api/{TASK}/get_challenge", timeout=120)
    if r.status_code != 200:
        raise RuntimeError(f"get_challenge failed {r.status_code}: {r.text[:300]}")
    return r.json()


def seconds_left(ch):
    try:
        end = datetime.datetime.fromisoformat(ch["end_time"].replace("Z", "+00:00"))
        return (end - datetime.datetime.now(datetime.timezone.utc)).total_seconds()
    except Exception:
        return float("nan")


def describe(x, d=0, name="root"):
    pad = "  " * d
    if isinstance(x, dict):
        print(f"{pad}{name}: dict keys={list(x.keys())}")
        for k, v in x.items():
            describe(v, d + 1, k)
    elif isinstance(x, list):
        shape, cur = [], x
        while isinstance(cur, list):
            shape.append(len(cur))
            cur = cur[0] if cur else None
        print(f"{pad}{name}: list shape={shape} leaf={type(cur).__name__} sample={str(x)[:100]}")
    elif isinstance(x, str):
        print(f"{pad}{name}: str len={len(x)} value={x[:80]!r}")
    else:
        print(f"{pad}{name}: {type(x).__name__} = {x}")


# ---------------------------------------------------------------- probe
def probe(token=None):
    if token:
        r = requests.get(BASE + f"/api/activate?task={TASK}&token={token}", timeout=60)
        print(f"activate -> {r.status_code} {r.text[:200]}")
    ch = get_challenge()
    json.dump(ch, open("challenge_probe.json", "w"))
    print("\n===== challenge structure (saved challenge_probe.json)")
    describe(ch)
    print(f"seconds left: {seconds_left(ch):.0f}")

    imgs = None
    for k in ["images", "data", "x"]:
        if k in ch:
            imgs = np.array(ch[k], dtype=np.float64)
    if imgs is None:
        print("no image key found - paste output")
        return
    imgs = imgs.reshape(len(imgs), 28, 28)
    print(f"\nimages {imgs.shape}, pixel range {imgs.min()}..{imgs.max()}, "
          f"integers: {np.allclose(imgs, np.round(imgs))}")
    tgt = None
    for k, v in ch.items():
        if k != "images" and isinstance(v, list) and len(v) == len(imgs):
            tgt = np.array(v)
            print(f"label list '{k}': {tgt[:20].tolist()} ... counts "
                  f"{np.bincount(tgt.astype(int).ravel(), minlength=10).tolist()}")

    P = predict(imgs)
    refused = (P < 0).any(1)
    print(f"\npredict originals: refused {refused.sum()} / {len(P)}")
    pred = P.argmax(1)
    print(f"predicted class counts: {np.bincount(pred[~refused], minlength=10).tolist()}")
    if tgt is not None and tgt.ndim == 1:
        print(f"already target class: {(pred == tgt.astype(int)).sum()}")
        print(f"mean prob of target class: {P[np.arange(len(P)), tgt.astype(int)].mean():.4f}")
        print(f"first 10 (pred, target, p_pred): "
              f"{[(int(a), int(b), round(float(P[i, a]), 3)) for i, (a, b) in enumerate(zip(pred[:10], tgt[:10].astype(int)))]}")

    z = predict(np.zeros((1, 28, 28)))[0]
    steal_zero = [0.11542318761348724, 0.05280318111181259, 0.11505082249641418, 0.163295716047287]
    print(f"\nzeros image -> {np.round(z[:4], 6).tolist()}  "
          f"(stealing model gave {np.round(steal_zero, 6).tolist()}) "
          f"same model: {np.allclose(z[:4], steal_zero, atol=1e-5)}")

    # small noise on challenge images: model sensitivity / refusals near them
    rng = np.random.default_rng(0)
    for s in [1, 5, 20]:
        Pn = predict(np.clip(imgs[:50] + rng.normal(0, s, (50, 28, 28)), 0, 255))
        print(f"noise sigma={s:2d}: refused {(Pn < 0).any(1).sum()}/50, "
              f"argmax changed {(Pn.argmax(1) != pred[:50]).sum()}/50")
    print(f"\nqueries used: {QUERIES}")


# ---------------------------------------------------------------- collect
def load_fmnist():
    if os.path.exists("fmnist.npz"):
        d = np.load("fmnist.npz")
        return d["xtr"], d["ytr"], d["xte"], d["yte"]
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    from tensorflow.keras.datasets import fashion_mnist
    (xtr, ytr), (xte, yte) = fashion_mnist.load_data()
    np.savez_compressed("fmnist.npz", xtr=xtr, ytr=ytr, xte=xte, yte=yte)
    return xtr, ytr, xte, yte


def collect():
    """soft labels of the target for Fashion-MNIST train (+test) images, resumable"""
    xtr, ytr, xte, yte = load_fmnist()
    X = np.concatenate([xtr, xte]).astype(np.float32)            # 70000 x 28 x 28
    n = int(os.environ.get("N", len(X)))
    X = X[:n]
    path = "soft_fmnist.npy"
    P = np.load(path) if os.path.exists(path) else np.full((n, 10), -1.0)
    if len(P) < n:
        P = np.concatenate([P, np.full((n - len(P), 10), -1.0)])
    todo = np.where((P < 0).any(1))[0]
    print(f"{n} images, {len(todo)} still to query (~{len(todo)/1000:.0f} min)", flush=True)
    t0 = time.time()
    for i in range(0, len(todo), 1000):
        idx = todo[i:i + 1000]
        P[idx] = predict(X[idx])
        np.save(path, P)
        done = n - (P < 0).any(1).sum()
        print(f"  {done}/{n} done, {time.time()-t0:.0f}s", flush=True)
    y = np.concatenate([ytr, yte])[:n]
    ok = ~(P < 0).any(1)
    print(f"finished. target accuracy vs true Fashion-MNIST labels: "
          f"{(P[ok].argmax(1) == y[ok]).mean():.4f}")


# ---------------------------------------------------------------- surrogate models (torch)
def torch_setup():
    import torch
    torch.set_num_threads(os.cpu_count() or 4)
    return torch


def make_model(arch):
    import torch.nn as nn
    if arch == "A":     # small VGG-like
        return nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.Conv2d(32, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
            nn.Flatten(), nn.Dropout(0.3), nn.Linear(64 * 7 * 7, 256), nn.ReLU(),
            nn.Dropout(0.3), nn.Linear(256, 10))
    if arch == "B":     # LeNet-like with 5x5 kernels
        return nn.Sequential(
            nn.Conv2d(1, 64, 5, padding=2), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 5, padding=2), nn.ReLU(), nn.MaxPool2d(2),
            nn.Flatten(), nn.Dropout(0.3), nn.Linear(128 * 7 * 7, 512), nn.ReLU(),
            nn.Dropout(0.3), nn.Linear(512, 10))
    raise ValueError(arch)


ARCHS = ["A", "B", "A", "B", "A"]


def train():
    """train NMODELS surrogates on the target's soft labels (KL = soft cross-entropy)"""
    torch = torch_setup()
    import torch.nn.functional as F
    xtr, ytr, xte, yte = load_fmnist()
    if not os.path.exists("soft_fmnist.npy"):
        sys.exit("soft_fmnist.npy missing - run 'python evade.py collect' first")
    P = np.load("soft_fmnist.npy")
    X = np.concatenate([xtr, xte])[:len(P)].astype(np.float32) / 255.0
    ok = ~(P < 0).any(1)
    X, P = X[ok], P[ok]
    print(f"{len(X)} images with soft labels")
    rng = np.random.default_rng(0)
    perm = rng.permutation(len(X))
    va, tr = perm[:5000], perm[5000:]
    # adversarial points labelled by the target (from 'augment'): they teach the surrogate
    # where the target's decision boundaries are. Last 1000 held out for validation.
    va_aug = np.array([], dtype=int)
    if os.path.exists("aug_P.npy"):
        XA = np.load("aug_X.npy").astype(np.float32) / 255.0
        PA = np.load("aug_P.npy")
        oka = ~(PA < 0).any(1)
        XA, PA = XA[oka], PA[oka]
        n0 = len(X)
        X = np.concatenate([X, XA]); P = np.concatenate([P, PA])
        ia = np.arange(n0, len(X))
        va_aug = ia[-1000:]
        rep = int(os.environ.get("AUG_REPEAT", "3"))   # oversample boundary points
        tr = np.concatenate([tr] + [ia[:-1000]] * rep)
        print(f"+ {len(XA)} augmented (adversarial) points, x{rep} in training")
    Xt = torch.tensor(X[:, None]); Pt = torch.tensor(P, dtype=torch.float32)
    n_models = int(os.environ.get("NMODELS", "3"))
    finetune = os.environ.get("FINETUNE", "0") == "1"
    epochs = int(os.environ.get("EPOCHS", "3" if finetune else "8"))
    bs = 128
    for k in range(n_models):
        arch = ARCHS[k]
        torch.manual_seed(k)
        m = make_model(arch)
        if finetune and os.path.exists(f"surrogate_{k}.pt"):
            m.load_state_dict(torch.load(f"surrogate_{k}.pt", map_location="cpu")["state"])
            print(f"model {k}: fine-tuning existing weights")
        opt = torch.optim.Adam(m.parameters(), lr=1e-3)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, 5e-4 if finetune else 2e-3,
                                                    total_steps=epochs * (len(tr) // bs + 1))
        t0 = time.time()
        for ep in range(epochs):
            m.train()
            idx = torch.tensor(rng.permutation(tr))
            for i in range(0, len(idx), bs):
                b = idx[i:i + bs]
                xb, pb = Xt[b], Pt[b]
                # light augmentation on 1/3 of the batches: shift by 1 px (labels stay ~valid)
                if rng.random() < 1 / 3:
                    dx, dy = rng.integers(-1, 2, 2)
                    xb = torch.roll(xb, shifts=(int(dx), int(dy)), dims=(2, 3))
                loss = -(pb * F.log_softmax(m(xb), 1)).sum(1).mean()
                opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            m.eval()
            with torch.no_grad():
                zv = torch.cat([m(Xt[va[j:j + 1000]]) for j in range(0, len(va), 1000)])
            agree = (zv.argmax(1).numpy() == P[va].argmax(1)).mean()
            kl = (Pt[va] * (torch.log(Pt[va].clamp_min(1e-12)) - F.log_softmax(zv, 1))).sum(1).mean()
            msg = ""
            if len(va_aug):
                with torch.no_grad():
                    za = m(Xt[va_aug])
                msg = f"  agreement on adversarial points {(za.argmax(1).numpy() == P[va_aug].argmax(1)).mean():.4f}"
            print(f"model {k} ({arch}) epoch {ep+1}/{epochs}: agreement {agree:.4f}  KL {kl:.4f}{msg}  "
                  f"{time.time()-t0:.0f}s", flush=True)
        torch.save({"arch": arch, "state": m.state_dict()}, f"surrogate_{k}.pt")
    print("saved surrogate_*.pt")


def load_models():
    torch = torch_setup()
    ms = []
    k = 0
    while os.path.exists(f"surrogate_{k}.pt"):
        d = torch.load(f"surrogate_{k}.pt", map_location="cpu")
        m = make_model(d["arch"]); m.load_state_dict(d["state"]); m.eval()
        for p in m.parameters():
            p.requires_grad_(False)
        ms.append(m)
        k += 1
    if not ms:
        sys.exit("no surrogate_*.pt - run 'python evade.py train' first")
    return ms


# ---------------------------------------------------------------- attack on the surrogate
def attack(models, x0, tgt, eps):
    """targeted momentum-BIM with C&W margin loss on the ensemble.
    x0: (n,28,28) pixels 0..255, tgt: (n,) ints, eps: (n,) L-inf budgets in pixel scale.
    returns adversarials (n,28,28) in 0..255"""
    torch = torch_setup()
    steps = int(os.environ.get("STEPS", "60"))
    kappa = float(os.environ.get("KAPPA", "5"))
    mu = float(os.environ.get("MU", "1.0"))
    X0 = torch.tensor(np.asarray(x0, dtype=np.float32)[:, None] / 255.0)
    T = torch.tensor(np.asarray(tgt, dtype=np.int64))
    E = torch.tensor(np.asarray(eps, dtype=np.float32) / 255.0).view(-1, 1, 1, 1)
    alpha = 2.5 * E / steps
    onehot = torch.nn.functional.one_hot(T, 10).bool()
    x = X0.clone()
    g = torch.zeros_like(x)
    l2 = NORM == "l2"

    def l2n(v):
        return v.flatten(1).norm(dim=1).view(-1, 1, 1, 1) + 1e-12
    for _ in range(steps):
        x.requires_grad_(True)
        loss = 0.0
        for m in models:
            z = m(x)
            zt = z.gather(1, T[:, None]).squeeze(1)
            zo = z.masked_fill(onehot, -1e9).max(1).values
            loss = loss + torch.clamp(zo - zt, min=-kappa).sum()
        grad, = torch.autograd.grad(loss, x)
        g = mu * g + grad / (grad.abs().mean((1, 2, 3), keepdim=True) + 1e-12)
        if l2:      # L2-PGD step: move along normalised momentum, project onto L2 ball
            x = x.detach() - alpha * g / l2n(g)
            d = x - X0
            x = (X0 + d * torch.clamp(E / l2n(d), max=1.0)).clamp(0, 1)
        else:       # L-inf BIM step
            x = x.detach() - alpha * g.sign()
            x = torch.min(torch.max(x, X0 - E), X0 + E).clamp(0, 1)
    adv = x.detach().numpy()[:, 0] * 255.0
    if os.environ.get("ROUND", "0") == "1":
        adv = np.clip(np.round(adv), 0, 255)
    return adv.astype(np.float32)


def surrogate_predict(models, x):
    torch = torch_setup()
    X = torch.tensor(np.asarray(x, dtype=np.float32)[:, None] / 255.0)
    with torch.no_grad():
        return np.mean([torch.softmax(m(X), 1).numpy() for m in models], 0)


# ---------------------------------------------------------------- binary search with the target
def search(models, x0, tgt, deadline=None):
    """per image binary search over the eps ladder; success = target model's argmax == tgt"""
    levels = np.array([float(v) for v in os.environ.get(
        "EPS_LEVELS", DEFAULT_LEVELS[NORM]).split(",")])
    L = len(levels)
    n = len(x0)
    start = int(os.environ.get("START", str(L // 2)))
    lo = np.full(n, -1)                # highest level known to FAIL
    hi = np.full(n, L)                 # lowest level known to SUCCEED (L = none yet)
    cur = np.full(n, start)
    fallback = np.array(x0, dtype=np.float32).copy()   # adversarial at highest tried level
    fb_level = np.full(n, -1)
    best = fallback.copy()             # adversarial at level hi (lowest successful)
    rnd = 0
    while True:
        active = np.where((hi - lo > 1) & (lo < L - 1))[0]
        if len(active) == 0:
            break
        if deadline is not None and deadline() < float(os.environ.get("SAFETY", "45")) + 60:
            print(f"  stopping search: {deadline():.0f}s left (rest reserved for shrink)")
            break
        rnd += 1
        t0 = time.time()
        adv = attack(models, x0[active], tgt[active], levels[cur[active]])
        t1 = time.time()
        P = predict(adv)
        ok = (P.argmax(1) == tgt[active]) & ~(P < 0).any(1)
        for j, i in enumerate(active):
            if cur[i] > fb_level[i]:
                fb_level[i] = cur[i]; fallback[i] = adv[j]
            if ok[j]:
                hi[i] = cur[i]; best[i] = adv[j]
            else:
                lo[i] = cur[i]
            cur[i] = (lo[i] + hi[i]) // 2
        solved = hi < L
        print(f"  round {rnd}: queried {len(active)} (attack {t1-t0:.1f}s, query {time.time()-t1:.1f}s)"
              f"  success this round {ok.sum()}/{len(active)}  solved so far {solved.sum()}/{n}"
              + (f"  {deadline():.0f}s left" if deadline else ""), flush=True)
    solved = hi < L
    best[~solved] = fallback[~solved]
    used = np.where(solved, levels[np.minimum(hi, L - 1)], np.nan)
    report(best, x0, solved, "after eps search")
    print(f"  eps level of solved: median {np.nanmedian(used) if solved.any() else float('nan'):g}"
          f"  counts {dict(zip(*np.unique(used[solved], return_counts=True))) if solved.any() else {}}")
    best = shrink(x0, tgt, best, solved, deadline)
    report(best, x0, solved, "after shrink")
    return best, solved


def report(adv, x0, solved, what):
    n = len(x0)
    d = (np.asarray(adv, dtype=np.float32) - np.asarray(x0, dtype=np.float32)).reshape(n, -1)
    print(f"\n  [{what}] solved {solved.sum()}/{n}   distortion (0..255 scale, solved only): "
          f"L2 mean {np.linalg.norm(d[solved], axis=1).mean() if solved.any() else 0:.1f} "
          f"(= {np.linalg.norm(d[solved] / 255, axis=1).mean() if solved.any() else 0:.3f} in 0..1)  "
          f"Linf mean {np.abs(d[solved]).max(1).mean() if solved.any() else 0:.1f}", flush=True)


def shrink(x0, tgt, best, solved, deadline=None):
    """scale each successful perturbation toward the original: x0 + a*(adv-x0), binary search on
    a in [0,1] with target queries (keeps the largest-known-good being the smallest a that works)"""
    rounds = int(os.environ.get("SHRINK", "4"))
    x0 = np.asarray(x0, dtype=np.float32)
    D = best - x0
    lo = np.zeros(len(x0))          # a known to fail (0 = original image)
    hi = np.ones(len(x0))           # a known to succeed
    idx = np.where(solved)[0]
    for r in range(rounds):
        if len(idx) == 0:
            break
        if deadline is not None and deadline() < float(os.environ.get("SAFETY", "45")):
            print(f"  stopping shrink: {deadline():.0f}s left")
            break
        a = (lo[idx] + hi[idx]) / 2
        cand = x0[idx] + a[:, None, None] * D[idx]
        if os.environ.get("ROUND", "0") == "1":
            cand = np.clip(np.round(cand), 0, 255)
        cand = cand.astype(np.float32)
        P = predict(cand)
        ok = (P.argmax(1) == tgt[idx]) & ~(P < 0).any(1)
        hi[idx[ok]] = a[ok]; best[idx[ok]] = cand[ok]
        lo[idx[~ok]] = a[~ok]
        print(f"  shrink round {r+1}: {ok.sum()}/{len(idx)} still target at mean scale "
              f"{a.mean():.3f}   mean kept scale {hi[solved].mean():.3f}"
              + (f"  {deadline():.0f}s left" if deadline else ""), flush=True)
    return best


# ---------------------------------------------------------------- augment (Papernot-style)
def augment():
    """make targeted adversarials of Fashion-MNIST TRAIN images on the surrogate, scaled to
    random fractions (so many lie near the target's boundary), ask the target for their labels
    and store them -> 'FINETUNE=1 python evade.py train' learns the target's boundaries.
    N_AUG images per run (~1 min of quota per 1000), appends to aug_X.npy / aug_P.npy."""
    models = load_models()
    xtr, ytr, xte, yte = load_fmnist()
    n = int(os.environ.get("N_AUG", "10000"))
    have = len(np.load("aug_P.npy")) if os.path.exists("aug_P.npy") else 0
    rng = np.random.default_rng(1000 + have)
    print(f"{have} augmented points so far, making {n} more (~{n/1000:.0f} min)", flush=True)
    t0 = time.time()
    for i in range(0, n, 1000):
        b = min(1000, n - i)
        x0 = xtr[rng.integers(0, len(xtr), b)].astype(np.float32)
        pred = surrogate_predict(models, x0).argmax(1)
        tgt = (pred + rng.integers(1, 10, b)) % 10
        if NORM == "l2":
            eps = np.exp(rng.uniform(np.log(128), np.log(3072), b))
        else:
            eps = np.exp(rng.uniform(np.log(4), np.log(128), b))
        adv = attack(models, x0, tgt, eps)
        a = rng.uniform(0.3, 1.0, b)[:, None, None]
        xa = (x0 + a * (adv - x0)).astype(np.float32)
        P = predict(xa)
        hit = (P.argmax(1) == tgt).mean()
        XA = np.concatenate([np.load("aug_X.npy"), xa]) if os.path.exists("aug_X.npy") else xa
        PA = np.concatenate([np.load("aug_P.npy"), P]) if os.path.exists("aug_P.npy") else P
        np.save("aug_X.npy", XA.astype(np.float32)); np.save("aug_P.npy", PA)
        print(f"  {i+b}/{n}: target hit {hit:.1%} on this chunk, total stored {len(PA)}, "
              f"{time.time()-t0:.0f}s", flush=True)


# ---------------------------------------------------------------- test (dry run, no challenge)
def test():
    models = load_models()
    xtr, ytr, xte, yte = load_fmnist()
    n = int(os.environ.get("N", "300"))
    x0 = xte[-n:].astype(np.float32)          # last test images
    rng = np.random.default_rng(1)
    pred = surrogate_predict(models, x0).argmax(1)
    tgt = (pred + rng.integers(1, 10, n)) % 10   # random target != (surrogate) prediction
    e = 512.0 if NORM == "l2" else 32.0
    surr_ok = surrogate_predict(models, attack(models, x0, tgt, np.full(n, e))).argmax(1) == tgt
    print(f"white-box check ({NORM}): surrogate fooled at eps={e:g} for {surr_ok.mean():.1%}")
    t0 = time.time()
    search(models, x0, tgt)
    print(f"took {time.time()-t0:.0f}s, queries {QUERIES}")


# ---------------------------------------------------------------- solve
def find_images_targets(ch):
    imgs = None
    for k in ["images", "data", "x"]:
        if k in ch:
            imgs = np.array(ch[k], dtype=np.float32).reshape(-1, 28, 28)
            ik = k
    tgt = None
    for k, v in ch.items():
        if k != ik and isinstance(v, list) and len(v) == len(imgs):
            a = np.array(v)
            if a.ndim == 2 and a.shape[1] == 10:     # one-hot targets
                a = a.argmax(1)
            tgt = a.astype(np.int64).ravel(); tk = k
    if tgt is None:
        sys.exit(f"no target list found in challenge keys {list(ch.keys())} - paste this")
    print(f"images key '{ik}' {imgs.shape}, targets key '{tk}' counts {np.bincount(tgt, minlength=10).tolist()}")
    return imgs, tgt


def submit(adv):
    url = BASE + f"/api/{TASK}/solve_challenge"
    A = np.asarray(adv, dtype=np.float32).reshape(-1, 28, 28, 1)
    tries = [
        ("raw float32 (Nx28x28x1)", dict(data=A.tobytes(),
                                         headers={"Content-Type": "application/octet-stream"})),
        ("json {'data': X}", dict(json={"data": A.tolist()})),
    ]
    for name, kw in tries:
        r = requests.post(url, timeout=300, **kw)
        print(f"  submit as {name}: {r.status_code} {r.text[:1000]}")
        if r.status_code == 200:
            return name, r.text
    return None, None


def solve():
    models = load_models()          # load before the clock starts
    ch = get_challenge()
    print(f"challenge {ch.get('start_time')} -> {ch.get('end_time')}  ({seconds_left(ch):.0f}s left)")
    if seconds_left(ch) < 200:
        # an old/expired challenge has to be "solved" once (gives an error, no token)
        # before get_challenge hands out a new one
        if seconds_left(ch) > 0:
            print(f"only {seconds_left(ch):.0f}s left - waiting for it to expire")
            time.sleep(seconds_left(ch) + 2)
        r = requests.post(BASE + f"/api/{TASK}/solve_challenge", data=b"\0" * 4, timeout=60,
                          headers={"Content-Type": "application/octet-stream"})
        print(f"cleared old challenge: {r.status_code} {r.text[:150]}")
        ch = get_challenge()
        print(f"new challenge {ch.get('start_time')} -> {ch.get('end_time')}  ({seconds_left(ch):.0f}s left)")
    x0, tgt = find_images_targets(ch)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    np.savez(f"challenge_{stamp}.npz", x0=x0, tgt=tgt)
    adv, solved = search(models, x0, tgt, deadline=lambda: seconds_left(ch))
    np.save(f"adv_{stamp}.npy", adv)
    fmt, txt = submit(adv)
    with open("solve_log.txt", "a") as f:
        f.write(f"{stamp} solved={int(solved.sum())}/{len(x0)} fmt={fmt} "
                f"EPS_LEVELS={os.environ.get('EPS_LEVELS','default')}\n{txt}\n\n")
    if fmt is None:
        print("\nno submission format accepted - paste this output")
    else:
        print("\nTOKEN / RESPONSE (also in solve_log.txt):\n" + txt)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "probe":
        probe(sys.argv[2] if len(sys.argv) > 2 else None)
    elif cmd == "collect":
        collect()
    elif cmd == "train":
        train()
    elif cmd == "augment":
        augment()
    elif cmd == "test":
        test()
    elif cmd == "solve":
        solve()
    else:
        print(__doc__)
