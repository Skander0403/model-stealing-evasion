"""probe3: PNG upload format, batching, closeness threshold, environment check.
Run in ~/python/u5/stealing (needs challenge_probe.json from probe.py):
    python probe3.py
"""
import io, json, sys, importlib, urllib.request
import numpy as np

BASE = "http://127.0.0.1:8000"

print("===== environment")
print("python", sys.version.split()[0])
for m in ["requests", "PIL", "torch", "torchvision", "tensorflow", "sklearn"]:
    try:
        mod = importlib.import_module(m)
        print(f"  {m:12s} OK {getattr(mod, '__version__', '')}")
    except Exception as e:
        print(f"  {m:12s} MISSING ({type(e).__name__})")
try:
    import torch
    print("  cuda:", torch.cuda.is_available(), " threads:", torch.get_num_threads())
except Exception:
    pass
import os
print("  cpus:", os.cpu_count())
try:
    urllib.request.urlopen("https://github.com", timeout=8)
    print("  internet: OK")
except Exception as e:
    print("  internet: NO", repr(e)[:120])

import requests
from PIL import Image


def png_bytes(a):
    a = np.clip(np.rint(a), 0, 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(a, mode="L").save(buf, format="PNG")
    return buf.getvalue()


def predict(arrs, field="image"):
    files = [(field, (f"img{i}.png", png_bytes(a), "image/png")) for i, a in enumerate(arrs)]
    r = requests.post(BASE + "/api/predict", files=files, timeout=120)
    return r.status_code, r.text, r.history


def short(t, n=700):
    return t if len(t) <= n else t[:n] + f" ... ({len(t)} chars)"


ch = json.load(open("challenge_probe.json"))
imgs = np.array(ch["images"], dtype=np.float64)
print("\nchallenge images", imgs.shape)

print("\n===== 1) one blank PNG")
st, txt, hist = predict([np.zeros((28, 28))])
print(st, [h.status_code for h in hist], short(txt))

print("\n===== 2) two images in one request (blank + random)")
rng = np.random.default_rng(0)
st, txt, hist = predict([np.zeros((28, 28)), rng.integers(0, 256, (28, 28))])
print(st, short(txt))

print("\n===== 3) closeness: challenge image 0 + gaussian noise of growing size")
x = imgs[0]
for sigma in [0, 2, 5, 10, 20, 40, 70]:
    xn = np.clip(x + rng.normal(0, sigma, x.shape), 0, 255)
    xn = np.rint(xn)
    d = xn - x
    st, txt, _ = predict([xn])
    print(f"sigma={sigma:3d} L2={np.linalg.norm(d):7.1f} Linf={np.abs(d).max():4.0f} "
          f"L2/255={np.linalg.norm(d)/255:5.2f} -> {st} {short(txt, 300)}")

print("\n===== 4) closeness: shifted by 1 / 2 pixels, flipped")
for name, xs in [("shift1", np.roll(x, 1, axis=1)), ("shift2", np.roll(x, 2, axis=1)),
                 ("flipLR", x[:, ::-1]), ("other challenge img 1", imgs[1])]:
    d = xs - x
    st, txt, _ = predict([xs])
    print(f"{name:22s} L2={np.linalg.norm(d):7.1f} -> {st} {short(txt, 300)}")

print("\n===== 5) get_challenge again (same challenge or new?)")
r = requests.get(BASE + "/api/stealing/get_challenge", timeout=60)
j = r.json()
print(r.status_code, j.get("start_time"), j.get("end_time"),
      "same images:", np.array_equal(np.array(j["images"]), imgs))
