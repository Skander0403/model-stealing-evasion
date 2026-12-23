"""probe5: body = raw float32 bytes. Find scale (0-255 vs 0-1), batching, closeness rule.
    python probe5.py
"""
import json, time
import numpy as np
import requests

BASE = "http://127.0.0.1:8000"
rng = np.random.default_rng(2)


def short(t, n=500):
    return t if len(t) <= n else t[:n] + f" ... ({len(t)} chars)"


def post_raw(arr, dtype=np.float32, ctype="application/octet-stream"):
    body = np.ascontiguousarray(arr, dtype=dtype).tobytes()
    r = requests.post(BASE + "/api/predict", data=body,
                      headers={"Content-Type": ctype}, timeout=120)
    return r.status_code, r.text


ch = json.load(open("challenge_probe.json"))
imgs = np.array(ch["images"], dtype=np.float64)          # (300, 28, 28), 0..255
far = np.roll(imgs[1], 4, axis=0)                        # a coat moved down 4 px (hopefully allowed)
rnd = rng.integers(0, 256, (28, 28)).astype(float)

print("===== 1) single image, dtype / scale")
for name, a, dt in [("float32 0-255  random", rnd, np.float32),
                    ("float32 0-1    random", rnd / 255, np.float32),
                    ("int32   0-255  random", rnd, np.int32),
                    ("float32 0-255  coat+4px", far, np.float32),
                    ("float32 0-1    coat+4px", far / 255, np.float32),
                    ("int32   0-255  coat+4px", far, np.int32)]:
    st, txt = post_raw(a, dt)
    print(f"{name:26s} -> {st} {short(txt)}")

print("\n===== 2) batching: 3 images concatenated (float32 0-255, then 0-1)")
three = np.stack([rnd, far, np.zeros((28, 28))])
for sc in [1, 255]:
    st, txt = post_raw(three / sc)
    print(f"scale /{sc}: {st} {short(txt, 900)}")

print("\n===== 3) closeness vs challenge image 0 (both scales)")
c = imgs[0]
for sc in [1, 255]:
    print(f"--- scale /{sc}")
    for sigma in [0, 3, 8, 15, 25, 40, 60]:
        xn = np.clip(c + rng.normal(0, sigma, c.shape), 0, 255)
        d = xn - c
        st, txt = post_raw(xn / sc)
        print(f"sigma={sigma:3d} L2={np.linalg.norm(d):7.1f} Linf={np.abs(d).max():4.0f} "
              f"-> {st} {short(txt, 220)}")
    for nm, xs in [("shift1", np.roll(c, 1, axis=1)), ("shift3", np.roll(c, 3, axis=1)),
                   ("flipLR", c[:, ::-1]), ("img0*0.7", c * 0.7)]:
        d = xs - c
        st, txt = post_raw(xs / sc)
        print(f"{nm:10s} L2={np.linalg.norm(d):7.1f} -> {st} {short(txt, 220)}")

print("\n===== 4) speed: 20 single requests, then one 100-image batch")
t = time.time()
for _ in range(20):
    st, _ = post_raw(rng.integers(0, 256, (28, 28)).astype(float))
print(f"20 singles: {time.time()-t:.2f}s last status {st}")
t = time.time()
st, txt = post_raw(rng.integers(0, 256, (100, 28, 28)).astype(float))
print(f"batch 100: {st} {time.time()-t:.2f}s {short(txt, 300)}")
