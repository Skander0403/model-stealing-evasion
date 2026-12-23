"""Probe the stealing service: activate, get a challenge, discover request formats.
Usage:  python probe.py YOUR_TOKEN      (token only needed the first time)
"""
import json, sys, base64, io
import urllib.request, urllib.error

BASE = "http://127.0.0.1:8000"


def call(method, path, body=None, raw=False):
    data = None
    headers = {}
    if body is not None:
        data = json.dumps(body).encode()
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(BASE + path, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            status, txt, ctype = r.status, r.read(), r.headers.get("Content-Type")
    except urllib.error.HTTPError as e:
        status, txt, ctype = e.code, e.read(), e.headers.get("Content-Type")
    except Exception as e:
        return None, repr(e), None
    return status, txt if raw else txt.decode(errors="replace"), ctype


def describe(x, depth=0, name="root"):
    """Print structure of JSON without dumping huge arrays."""
    pad = "  " * depth
    if isinstance(x, dict):
        print(f"{pad}{name}: dict keys={list(x.keys())}")
        for k, v in x.items():
            describe(v, depth + 1, k)
    elif isinstance(x, list):
        shape, cur = [], x
        while isinstance(cur, list):
            shape.append(len(cur))
            cur = cur[0] if cur else None
        print(f"{pad}{name}: list shape={shape} leaf={type(cur).__name__} sample={str(cur)[:80]}")
        if x and isinstance(x[0], dict):
            describe(x[0], depth + 1, name + "[0]")
    elif isinstance(x, str):
        print(f"{pad}{name}: str len={len(x)} start={x[:80]!r}")
        if len(x) > 200:
            try:
                b = base64.b64decode(x[:4000] + "=" * (-len(x[:4000]) % 4))
                print(f"{pad}  (base64? first bytes {b[:16]!r})")
            except Exception:
                pass
    else:
        print(f"{pad}{name}: {type(x).__name__} = {x}")


def show(title, res, maxlen=1500):
    status, txt, ctype = res
    print(f"\n===== {title} -> status {status}, type {ctype}")
    try:
        j = json.loads(txt)
        s = json.dumps(j)
        if len(s) <= maxlen:
            print(s)
        else:
            print(f"(long JSON, {len(s)} chars) structure:")
            describe(j)
        return j
    except Exception:
        print(str(txt)[:maxlen])
        return None


if len(sys.argv) > 1:
    show("activate", call("GET", f"/api/activate?task=stealing&token={sys.argv[1]}"))

for p in ["/", "/api", "/api/stealing", "/docs", "/redoc"]:
    show("GET " + p, call("GET", p), 400)

# empty / wrong bodies -> validation errors reveal expected field names
show("POST /api/predict  (no body)", call("POST", "/api/predict"))
show("POST /api/predict  {}", call("POST", "/api/predict", {}))
show("GET  /api/predict", call("GET", "/api/predict"))
show("POST /api/stealing/solve_challenge (no body)", call("POST", "/api/stealing/solve_challenge"))
show("POST /api/stealing/solve_challenge {}", call("POST", "/api/stealing/solve_challenge", {}))

ch = show("GET /api/stealing/get_challenge", call("GET", "/api/stealing/get_challenge"))
if ch is not None:
    with open("challenge_probe.json", "w") as f:
        json.dump(ch, f)
    print("\nsaved full challenge to challenge_probe.json")
