"""probe4: find the predict format (base64 of raw uint8 pixels), then batching + closeness.
    python probe4.py
"""
import base64, json
import numpy as np
import requests

BASE = "http://127.0.0.1:8000"
rng = np.random.default_rng(1)


def b64(a):
    a = np.clip(np.rint(a), 0, 255).astype(np.uint8).reshape(28, 28, 1)
    return base64.b64encode(a.tobytes()).decode()


def short(t, n=600):
    return t if len(t) <= n else t[:n] + f" ... ({len(t)} chars)"


def post(**kw):
    r = requests.post(BASE + "/api/predict", timeout=120, **kw)
    return r.status_code, r.text


x = rng.integers(0, 256, (28, 28)).astype(float)   # random image, far from everything
s = b64(x)
variants = [
    ("json [b64]", dict(json=[s])),
    ("json {'data':[b64]}", dict(json={"data": [s]})),
    ("json {'images':[b64]}", dict(json={"images": [s]})),
    ("json {'image':b64}", dict(json={"image": s})),
    ("json b64 string", dict(json=s)),
    ("raw body b64", dict(data=s)),
]
ok = None
print("===== 1) formats")
for name, kw in variants:
    st, txt = post(**kw)
    print(f"{name:24s} -> {st} {short(txt)}")
    if st == 200 and ok is None and '"data": []' not in txt.replace(" ", " "):
        ok = name, kw

if ok is None:
    print("\nno format worked - paste this output")
    raise SystemExit

name, kw = ok
print(f"\nWORKING FORMAT: {name}")


def wrap(strs):
    """build request kwargs in the working format for a list of b64 strings"""
    if name == "json [b64]":
        return dict(json=strs)
    if name == "json {'data':[b64]}":
        return dict(json={"data": strs})
    if name == "json {'images':[b64]}":
        return dict(json={"images": strs})
    return None


def pred(arrs):
    kw2 = wrap([b64(a) for a in arrs])
    if kw2 is None:
        return None, "batch format unknown"
    return post(**kw2)


print("\n===== 2) batch of 3 (zeros, random, ones*128)")
st, txt = pred([np.zeros((28, 28)), x, np.full((28, 28), 128.0)])
print(st, short(txt, 1500))

print("\n===== 3) closeness vs challenge image 0")
ch = json.load(open("challenge_probe.json"))
imgs = np.array(ch["images"], dtype=float)
c = imgs[0]
for sigma in [0, 3, 8, 15, 25, 40, 60, 90]:
    xn = np.rint(np.clip(c + rng.normal(0, sigma, c.shape), 0, 255))
    d = xn - c
    st, txt = pred([xn])
    print(f"sigma={sigma:3d} L2={np.linalg.norm(d):7.1f} Linf={np.abs(d).max():4.0f} "
          f"MSE={np.mean(d**2):8.1f} -> {st} {short(txt, 250)}")
for nm, xs in [("shift1", np.roll(c, 1, axis=1)), ("shift3", np.roll(c, 3, axis=1)),
               ("flipLR", c[:, ::-1]), ("challenge img 1", imgs[1]), ("img0*0.7", c * 0.7)]:
    d = xs - c
    st, txt = pred([xs])
    print(f"{nm:16s} L2={np.linalg.norm(d):7.1f} -> {st} {short(txt, 250)}")

print("\n===== 4) batch of 100 random images (speed / limit)")
import time
t = time.time()
st, txt = pred([rng.integers(0, 256, (28, 28)) for _ in range(100)])
print(st, f"{time.time()-t:.2f}s", short(txt, 300))
