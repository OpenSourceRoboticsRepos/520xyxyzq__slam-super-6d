#!/usr/bin/env python3
"""Fetch individual files from the BOP YCB-Video zips on Hugging Face with
HTTP range requests, so that only the needed frames are downloaded (the full
dataset is ~265 GB; the BOP archives are ~100 GB).

Works for single zips (ycbv_test_all.zip, ycbv_models.zip) and for the split
archive ycbv_train_real.z01 + ycbv_train_real.zip (zip64, two disks).

Examples:
  # 3D models (eval point clouds)
  fetch_ycbv.py --zip ycbv_models --out <data> \
      --match models_eval/obj_000009.ply
  # every 2nd RGB frame of test scene 49
  fetch_ycbv.py --zip ycbv_test_all --scene 49 --step 2 --out <data>
  # RGB frames of training scene 2 listed in a TUM pseudo-label file
  fetch_ycbv.py --zip ycbv_train_real --scene 2 --stamps labels.txt \
      --out <data>
"""
import argparse
import os
import struct
import time
import urllib.error
import urllib.request
import zlib
from concurrent.futures import ThreadPoolExecutor

BASE = "https://huggingface.co/datasets/bop-benchmark/ycbv/resolve/main/"
PARTS = {"ycbv_train_real": ["ycbv_train_real.z01", "ycbv_train_real.zip"]}


def http_size(url):
    req = urllib.request.Request(url, method="HEAD")
    for k in range(8):
        try:
            with urllib.request.urlopen(req, timeout=60) as r:  # nosec B310
                return int(r.headers["Content-Length"])
        except urllib.error.HTTPError as e:
            if e.code != 429:
                raise
            time.sleep(15 * (k + 1))
    raise IOError("HEAD failed: %s" % url)


def http_range(url, start, end):
    """Bytes [start, end) of url."""
    req = urllib.request.Request(
        url, headers={"Range": "bytes=%d-%d" % (start, end - 1)})
    for k in range(10):
        try:
            with urllib.request.urlopen(req, timeout=120) as r:  # nosec B310
                data = r.read()
            if len(data) == end - start:
                return data
        except urllib.error.HTTPError as e:
            # Hugging Face rate limit: back off
            time.sleep(15 * (k + 1) if e.code == 429 else 2)
        except OSError:
            time.sleep(2)
    raise IOError("range request failed: %s %d-%d" % (url, start, end))


class RemoteZip:
    def __init__(self, name):
        parts = PARTS.get(name, [name + ".zip"])
        self.urls = [BASE + p for p in parts]
        self.sizes = [http_size(u) for u in self.urls]
        self._read_central_dir()

    def _read_central_dir(self):
        url, size = self.urls[-1], self.sizes[-1]
        tail = http_range(url, max(0, size - 65536 - 22), size)
        i = tail.rfind(b"PK\x05\x06")
        (_, disk, cd_disk, _, n_tot, cd_size,
         cd_off, _) = struct.unpack("<IHHHHIIH", tail[i:i + 22])
        if cd_off == 0xFFFFFFFF or n_tot == 0xFFFF:
            j = tail.rfind(b"PK\x06\x07")
            _, z64_disk, z64_off, _ = struct.unpack("<IIQI", tail[j:j + 20])
            z64 = http_range(self.urls[z64_disk], z64_off, z64_off + 56)
            (_, _, _, _, _, cd_disk, _, n_tot, cd_size,
             cd_off) = struct.unpack("<IQHHIIQQQQ", z64)
        cd = self._read_span(cd_disk, cd_off, cd_size)
        self.entries = {}
        p = 0
        for _ in range(n_tot):
            (sig, _, _, _, method, _, _, _, csize, usize, nlen, xlen, clen,
             disk_start, _, _, loff) = struct.unpack(
                "<IHHHHHHIIIHHHHHII", cd[p:p + 46])
            assert sig == 0x02014B50, "bad central directory"
            name = cd[p + 46:p + 46 + nlen].decode()
            extra = cd[p + 46 + nlen:p + 46 + nlen + xlen]
            # zip64 extra field
            q = 0
            while q + 4 <= len(extra):
                hid, hlen = struct.unpack("<HH", extra[q:q + 4])
                if hid == 1:
                    vals = extra[q + 4:q + 4 + hlen]
                    k = 0
                    if usize == 0xFFFFFFFF:
                        usize = struct.unpack("<Q", vals[k:k + 8])[0]
                        k += 8
                    if csize == 0xFFFFFFFF:
                        csize = struct.unpack("<Q", vals[k:k + 8])[0]
                        k += 8
                    if loff == 0xFFFFFFFF:
                        loff = struct.unpack("<Q", vals[k:k + 8])[0]
                        k += 8
                    if disk_start == 0xFFFF:
                        disk_start = struct.unpack("<I", vals[k:k + 4])[0]
                q += 4 + hlen
            self.entries[name] = (disk_start, loff, csize, method)
            p += 46 + nlen + xlen + clen
        _ = (disk, usize)

    def _read_span(self, disk, off, n):
        out = b""
        while n > 0:
            take = min(n, self.sizes[disk] - off)
            out += http_range(self.urls[disk], off, off + take)
            n -= take
            disk, off = disk + 1, 0
        return out

    def read(self, name):
        disk, loff, csize, method = self.entries[name]
        hdr = self._read_span(disk, loff, 30)
        nlen, xlen = struct.unpack("<HH", hdr[26:30])
        start = loff + 30 + nlen + xlen
        if start >= self.sizes[disk]:
            start -= self.sizes[disk]
            disk += 1
        data = self._read_span(disk, start, csize)
        if method == 8:
            data = zlib.decompress(data, -15)
        return data


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--match", nargs="*", default=[],
                    help="exact member names to fetch")
    ap.add_argument("--scene", type=int, nargs="*", default=[],
                    help="BOP scene id(s)")
    ap.add_argument("--step", type=int, default=1, help="take every Nth frame")
    ap.add_argument("--stamps", help="TUM file, fetch frames round(10*t)+1;"
                    " may contain %%04d for the scene id")
    ap.add_argument("--extra", nargs="*",
                    default=["scene_gt.json", "scene_camera.json"])
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    rz = RemoteZip(args.zip)
    names = list(args.match)
    split = "test" if "test" in args.zip else "train_real"
    for scene in args.scene:
        pre = "%s/%06d/" % (split, scene)
        rgb = sorted(n for n in rz.entries
                     if n.startswith(pre + "rgb/") and n.endswith(".png"))
        if args.stamps:
            ids = set()
            sf = args.stamps % scene if "%" in args.stamps else args.stamps
            with open(sf) as f:
                for line in f:
                    if line.strip():
                        ids.add(int(round(float(line.split()[0]) * 10)) + 1)
            rgb = [n for n in rgb if int(os.path.basename(n)[:6]) in ids]
        else:
            rgb = rgb[::args.step]
        names += rgb + [pre + e for e in args.extra if pre + e in rz.entries]

    def fetch(name):
        dst = os.path.join(args.out, name)
        if os.path.exists(dst):
            return 0
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        data = rz.read(name)
        with open(dst + ".part", "wb") as f:
            f.write(data)
        os.replace(dst + ".part", dst)
        return len(data)

    with ThreadPoolExecutor(args.workers) as ex:
        total = sum(ex.map(fetch, names))
    print("[fetch] %s: %d files, %.1f MB downloaded" %
          (args.zip, len(names), total / 1e6))


if __name__ == "__main__":
    main()
