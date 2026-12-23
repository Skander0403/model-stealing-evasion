"""Stealing.

Idea: the service only refuses queries that are (almost) identical to a challenge image.
So we query each challenge image with a tiny perturbation +d and -d and average the two
answers (symmetric perturbations cancel the first-order error) -> nearly the exact softmax.

Request format (found by probing): POST /api/predict, body = raw float32 bytes of
N x 28 x 28 x 1 images with pixel values 0..255. Answer {"data": [[10 probs], ...]};
a refused (too close) image comes back as [-1, ..., -1].

Commands (run in ~/python/u5/stealing on the VM):
    python steal.py explore          # closeness threshold + which estimator is most accurate
    python steal.py solve            # solve the current challenge, prints the token
Env for solve: PERT=uniform|randsign|onepix  DELTA=<float>  EST=logpair|probpair|single
"""
import os, sys, json, time, datetime
import numpy as np
import requests

BASE = "http://127.0.0.1:8000"
EPS = 1e-12


# ---------------------------------------------------------------- service helpers
QUERIES = 0   # total images sent in this run


def predict(X, chunk=300):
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
            if waited == 0:
                print(f"    (quota reached after {QUERIES} queries, waiting...)", flush=True)
            time.sleep(5)
            waited += 5
            if waited > 180:
                raise RuntimeError("quota did not reset within 3 minutes: " + r.text[:200])
        if r.status_code != 200:
            raise RuntimeError(f"predict failed {r.status_code}: {r.text[:300]}")
        QUERIES += len(X[i:i + chunk])
        out.append(np.array(r.json()["data"], dtype=np.float64))
    return np.concatenate(out)


def refused(P):
    return (P < 0).any(axis=1)


def get_challenge():
    r = requests.get(BASE + "/api/stealing/get_challenge", timeout=120)
    if r.status_code != 200:
        raise RuntimeError(f"get_challenge failed {r.status_code}: {r.text[:300]}")
    j = r.json()
    return j, np.array(j["images"], dtype=np.float64)


def seconds_left(ch):
    end = datetime.datetime.fromisoformat(ch["end_time"].replace("Z", "+00:00"))
    return (end - datetime.datetime.now(datetime.timezone.utc)).total_seconds()


# ---------------------------------------------------------------- perturbations / estimators
def direction(kind, n, seed=0):
    """size-1 perturbation pattern per image, shape (n, 28, 28)"""
    rng = np.random.default_rng(seed)
    if kind == "uniform":
        return np.ones((n, 28, 28))
    if kind == "randsign":
        return rng.choice([-1.0, 1.0], size=(n, 28, 28))
    if kind == "onepix":
        D = np.zeros((n, 28, 28))
        D[:, 14, 14] = 1.0
        return D
    raise ValueError(kind)


def normalize(P):
    P = np.clip(P, EPS, None)
    return P / P.sum(axis=1, keepdims=True)


def combine(Pp, Pm, est):
    if est == "single":
        return normalize(Pp)
    if est == "probpair":
        return normalize((Pp + Pm) / 2)
    if est == "logpair":   # geometric mean = average of logits, renormalised
        L = (np.log(np.clip(Pp, EPS, None)) + np.log(np.clip(Pm, EPS, None))) / 2
        L -= L.max(axis=1, keepdims=True)
        return normalize(np.exp(L))
    raise ValueError(est)


def ce(Ptrue, Phat):
    return float(np.mean(-(Ptrue * np.log(np.clip(Phat, EPS, None))).sum(axis=1)))


# ---------------------------------------------------------------- explore
def explore():
    ch, C = get_challenge()
    print(f"challenge: {len(C)} images, {seconds_left(ch):.0f}s left (exploring does not need time)")
    # quota 1000/min -> small subsets: N_REF challenge images for the refusal test,
    # N_VAL shifted images (true output known) for the accuracy test
    n_ref = int(os.environ.get("N_REF", "50"))
    n_val = int(os.environ.get("N_VAL", "100"))
    V = np.roll(C[n_ref:n_ref + n_val], 2, axis=2)
    C = C[:n_ref]
    n = len(C)

    # validation set: challenge images shifted by 2 px (accepted, so we know their true output)
    Ptrue = predict(V)
    ok = ~refused(Ptrue)
    V, Ptrue = V[ok], Ptrue[ok]
    H = ce(Ptrue, Ptrue)
    print(f"validation images: {len(V)}   entropy of true outputs (best possible CE) = {H:.5f}")
    print(f"CE of uniform guess = {ce(Ptrue, np.full_like(Ptrue, 0.1)):.4f}\n")

    deltas = [float(d) for d in os.environ.get(
        "DELTAS", "1e-3,0.1,1,4").split(",")]
    kinds = os.environ.get("KINDS", "onepix,uniform,randsign").split(",")
    print(f"{'pert':9s} {'delta':>7s} | {'refused+':>8s} {'refused-':>8s} | "
          f"{'CE-H single':>11s} {'probpair':>9s} {'logpair':>9s}")
    for kind in kinds:
        Dc = direction(kind, n, seed=1)
        Dv = direction(kind, len(V), seed=2)
        for d in deltas:
            rp = refused(predict(C + d * Dc)).mean()
            rm = refused(predict(C - d * Dc)).mean()
            Pp, Pm = predict(V + d * Dv), predict(V - d * Dv)
            row = [ce(Ptrue, combine(Pp, Pm, e)) - H for e in ["single", "probpair", "logpair"]]
            print(f"{kind:9s} {d:7.4g} | {rp:8.1%} {rm:8.1%} | "
                  f"{row[0]:11.6f} {row[1]:9.6f} {row[2]:9.6f}", flush=True)
    print("\nCE-H = how much worse than perfect (0 = exact). Pick the smallest value whose "
          "refused+/refused- are 0%.")


# ---------------------------------------------------------------- solve
def estimate(C, kind, delta, est, max_doublings=20):
    """query C +/- delta*D; for refused images double delta until accepted"""
    n = len(C)
    D = direction(kind, n, seed=123)
    d = np.full(n, delta)
    Pp = np.full((n, 10), -1.0)
    Pm = np.full((n, 10), -1.0)
    todo = np.arange(n)
    for it in range(max_doublings):
        dd = d[todo][:, None, None]
        Pp[todo] = predict(C[todo] + dd * D[todo])
        if est != "single":
            Pm[todo] = predict(C[todo] - dd * D[todo])
        bad = refused(Pp[todo]) | (refused(Pm[todo]) if est != "single" else False)
        if it == 0:
            print(f"  first round: {bad.sum()} / {n} refused at delta={delta}")
        todo = todo[bad]
        if len(todo) == 0:
            break
        d[todo] *= 2
    if len(todo):
        print(f"  WARNING {len(todo)} images still refused -> uniform guess for those")
        Pp[todo] = 0.1
        Pm[todo] = 0.1
    if (d > delta).any():
        print(f"  delta had to grow for {(d > delta).sum()} images (max {d.max():g})")
    return combine(Pp, Pm, est)


def submit(P):
    """try the plausible submission formats until one is accepted"""
    url = BASE + "/api/stealing/solve_challenge"
    tries = [
        ("raw float32 (300x10)", dict(data=P.astype(np.float32).tobytes(),
                                      headers={"Content-Type": "application/octet-stream"})),
        ("json {'data': P}", dict(json={"data": P.tolist()})),
        ("json P", dict(json=P.tolist())),
    ]
    for name, kw in tries:
        r = requests.post(url, timeout=300, **kw)
        print(f"  submit as {name}: {r.status_code} {r.text[:1000]}")
        if r.status_code == 200:
            return name, r.text
    return None, None


def solve():
    kind = os.environ.get("PERT", "uniform")
    delta = float(os.environ.get("DELTA", "0.5"))
    est = os.environ.get("EST", "logpair")
    t0 = time.time()
    ch, C = get_challenge()
    left = seconds_left(ch)
    print(f"challenge {ch['start_time']} -> {ch['end_time']}  ({left:.0f}s left), {len(C)} images")
    if left < 5:
        print("challenge (almost) expired - wait / call again to get a new one")
    print(f"estimating with PERT={kind} DELTA={delta} EST={est}")
    P = estimate(C, kind, delta, est)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    np.save(f"pred_{stamp}.npy", P)
    np.save(f"challenge_{stamp}.npy", C)
    print(f"  predictions shape {P.shape}, saved pred_{stamp}.npy, took {time.time()-t0:.1f}s")
    print(f"  predicted class counts: {np.bincount(P.argmax(1), minlength=10).tolist()}")
    fmt, txt = submit(P)
    with open("solve_log.txt", "a") as f:
        f.write(f"{stamp} PERT={kind} DELTA={delta} EST={est} fmt={fmt}\n{txt}\n\n")
    if fmt is None:
        print("\nno submission format accepted - paste this output")
    else:
        print("\nTOKEN / RESPONSE (also in solve_log.txt):\n" + txt)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "explore":
        explore()
    elif cmd == "solve":
        solve()
    else:
        print(__doc__)
