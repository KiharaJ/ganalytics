"""Robust chunked downloader for the CLIP ViT-B/32 model (resumable, survives
flaky SSL by transferring small Range chunks with per-chunk retry)."""
import hashlib
import os
import time
import urllib.request

URL = ("https://openaipublic.azureedge.net/clip/models/"
       "40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af/ViT-B-32.pt")
SHA = "40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af"
DEST = "weights/clip/ViT-B-32.pt"
CHUNK = 4 * 1024 * 1024  # 4 MB per request

os.makedirs(os.path.dirname(DEST), exist_ok=True)


def total_size() -> int:
    for _ in range(10):
        try:
            req = urllib.request.Request(URL, method="HEAD")
            with urllib.request.urlopen(req, timeout=30) as r:
                return int(r.headers["Content-Length"])
        except Exception as e:
            print("HEAD retry:", e, flush=True)
            time.sleep(2)
    raise SystemExit("could not get size")


# Start fresh to guarantee integrity (the earlier curl partial may be corrupt).
if os.path.exists(DEST):
    os.remove(DEST)

T = total_size()
print(f"total {T} bytes", flush=True)
fails = 0
while True:
    have = os.path.getsize(DEST) if os.path.exists(DEST) else 0
    if have >= T:
        break
    end = min(have + CHUNK - 1, T - 1)
    req = urllib.request.Request(URL, headers={"Range": f"bytes={have}-{end}"})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            data = r.read()
        if len(data) != (end - have + 1):
            raise IOError(f"short read {len(data)} != {end - have + 1}")
        with open(DEST, "ab") as f:
            f.write(data)
        fails = 0
        if (have // CHUNK) % 8 == 0:
            print(f"progress {os.path.getsize(DEST)}/{T}", flush=True)
    except Exception as e:
        fails += 1
        print(f"chunk retry@{have}: {e}", flush=True)
        time.sleep(min(2 + fails * 0.5, 8))

digest = hashlib.sha256(open(DEST, "rb").read()).hexdigest()
print("DONE size", os.path.getsize(DEST), "sha_ok", digest == SHA, flush=True)
