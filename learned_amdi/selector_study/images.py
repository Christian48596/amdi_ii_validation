#!/usr/bin/env python3
"""Prepare the fixed 128² BSDS500/Mona Lisa observations for the selector study.

By default, download the pinned source files once. For offline use, supply
--bsds-archive (or --bsds-test-dir) and --mona-image. Only the test JPEGs are
read from the Berkeley archive. The manifest records original bytes, crop
coordinates in the original image, preprocessing and output pixel hashes.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import sys
import tarfile
import tempfile
from urllib.request import Request, urlopen
import warnings

import numpy as np
import PIL
from PIL import Image, features

from .cases import (
    BSDS_TEST_DIGEST, IMAGE_PROTOCOL, MONA_SHA1, REAL_SUITES, bsds_digest, check_images,
)

BSDS_PAGE = "https://www2.eecs.berkeley.edu/Research/Projects/CS/vision/grouping/resources.html"
BSDS_URL = "https://www2.eecs.berkeley.edu/Research/Projects/CS/vision/grouping/BSR/BSR_bsds500.tgz"
BSDS_SHA256 = "97e49d31764f3912f0c4122707d53062ac9e783ba0f095e447a4d53c1a41af8e"
MONA_PAGE = "https://commons.wikimedia.org/wiki/File:Mona_Lisa,_by_Leonardo_da_Vinci,_from_C2RMF.jpg"
MONA_URL = "https://upload.wikimedia.org/wikipedia/commons/b/b1/Mona_Lisa%2C_by_Leonardo_da_Vinci%2C_from_C2RMF.jpg"
MONA_SHA256 = "bf556b61296ccd8a5ae733f34f33ec819f3ea05c7c82f3c1215693834d65f418"
MONA_BOX = (1350, 1500, 6550, 6700)


def file_sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verified_source(local, cache, url, expected):
    if local is not None:
        if not local.is_file() or file_sha256(local) != expected:
            raise ValueError(f"source file missing or SHA-256 mismatch: {local}")
        return local
    if cache.is_file() and file_sha256(cache) == expected:
        return cache
    cache.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {url}", flush=True)
    with tempfile.NamedTemporaryFile(dir=cache.parent, delete=False) as temp:
        path = Path(temp.name)
    try:
        with path.open("wb") as destination:
            try:
                request = Request(url, headers={"User-Agent": "AMDI-validation/1.0 (Christian48596/amdi_ii_validation)"})
                with urlopen(request, timeout=120) as response:
                    shutil.copyfileobj(response, destination)
            except OSError as exc:
                raise OSError(f"download failed for {url}. Offline paths can be supplied with --bsds-archive, "
                              "--bsds-test-dir or --mona-image.") from exc
        if file_sha256(path) != expected:
            raise ValueError(f"downloaded file has a different SHA-256 digest: {url}")
        os.replace(path, cache)
    finally:
        path.unlink(missing_ok=True)
    return cache


def bsds_images(test_dir, archive):
    if test_dir is not None:
        if not test_dir.is_dir():
            raise FileNotFoundError(test_dir)
        for path in sorted(test_dir.glob("*.jpg")):
            yield path.name, path.read_bytes()
    else:
        # Stream untrusted archive members, never extract paths to the filesystem.
        with tarfile.open(archive, "r|gz") as tar:
            for member in tar:
                name = PurePosixPath(member.name)
                if name.parent != PurePosixPath("BSR/BSDS500/data/images/test") or name.suffix != ".jpg":
                    continue
                if not member.isfile() or not (0 < member.size < 10 * 1024 * 1024):
                    raise ValueError(f"invalid test JPEG member: {member.name}")
                with tar.extractfile(member) as image:
                    yield name.name, image.read()


def save_crop(crops, image):
    arr = np.ascontiguousarray(image, dtype=np.uint8)
    digest = hashlib.sha256(arr.tobytes()).hexdigest()
    target = crops / f"{digest}.npy"
    # Replace each crop atomically so a retry can also repair a damaged cache.
    with tempfile.NamedTemporaryFile(dir=crops, delete=False) as handle:
        tmp = Path(handle.name)
    try:
        with tmp.open('wb') as stream:
            np.save(stream, arr, allow_pickle=False)
        os.replace(tmp, target)
    finally:
        tmp.unlink(missing_ok=True)
    return digest


def prepare(suite, args):
    dest = args.output / suite
    supplied = (args.bsds_archive or args.bsds_test_dir) if suite == "bsds500" else args.mona_image
    if (dest / "manifest.json").exists() and not supplied:
        try:
            n = check_images(suite, args.output)
            print(f"{suite}: {n} verified existing crops", flush=True)
            return
        except (OSError, KeyError, ValueError, EOFError) as exc:
            print(f"Rebuilding {suite} after crop verification failed: {exc}", flush=True)
    crops = dest / "crops"
    crops.mkdir(parents=True, exist_ok=True)
    raw = args.output / "sources"
    if suite == "bsds500":
        archive = None if args.bsds_test_dir else verified_source(
            args.bsds_archive, raw / "BSR_bsds500.tgz", BSDS_URL, BSDS_SHA256)
        images = bsds_images(args.bsds_test_dir, archive)
        source_url = BSDS_PAGE
        recipe = "128x128 center crop at native resolution; left/top = floor((width/height - 128)/2)."
    else:
        source = verified_source(args.mona_image, raw / "Mona_Lisa_C2RMF.jpg", MONA_URL, MONA_SHA256)
        images = [("Mona_Lisa_C2RMF.jpg", source.read_bytes())]
        source_url = MONA_PAGE
        recipe = "Square crop of original C2RMF reproduction, resized to 128x128 using Pillow LANCZOS."
    rows = []
    for name, data in images:
        with warnings.catch_warnings():
            # Only the pinned C2RMF JPEG is larger than Pillow's default warning threshold.
            if suite == "mona_lisa":
                warnings.simplefilter("ignore", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(data)) as im:
                w, h = im.size
                if im.format != "JPEG":
                    raise ValueError(f"{name} is not a JPEG source")
                if suite == "bsds500":
                    if not Path(name).stem.isdigit() or sorted((h, w)) != [321, 481]:
                        raise ValueError(f"unexpected BSDS500 name or geometry: {name}, {w}x{h}")
                    x, y = (w - 128) // 2, (h - 128) // 2
                    box = (x, y, x + 128, y + 128)
                    crop = im.crop(box).convert("L")
                else:
                    if (w, h) != (7854, 11498):
                        raise ValueError("unexpected C2RMF source geometry")
                    box = MONA_BOX
                    crop = im.crop(box).convert("L").resize((128, 128), Image.Resampling.LANCZOS)
                row = dict(source_name=name, original_wh=[w, h], crop_xyxy=list(box),
                           source_sha256=hashlib.sha256(data).hexdigest(), crop_sha256=save_crop(crops, crop))
        if suite == "bsds500":
            row["git_blob_sha1"] = hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
        else:
            row["source_sha1"] = MONA_SHA1
        rows.append(row)
    rows.sort(key=lambda r: r["source_name"])
    if suite == "bsds500" and (len(rows) != 200 or bsds_digest(rows) != BSDS_TEST_DIGEST):
        raise ValueError("BSDS500 test images differ from the Berkeley mirror; use the original 200 JPEGs")
    doc = dict(protocol=IMAGE_PROTOCOL, suite=suite, source_url=source_url, crop_recipe=recipe,
               grayscale="Pillow convert('L'), ITU-R 601-2 luma; uint8 intensity divided by 255 at evaluation.",
               pillow_version=PIL.__version__, jpeg_version=features.version_codec("jpg"), images=rows)
    if suite == "mona_lisa":
        doc.update(credit="Leonardo da Vinci, Mona Lisa. Photographic reproduction by C2RMF, Public Domain Mark 1.0.",
                   source_file_url=MONA_URL, source_sha256=MONA_SHA256)
    else:
        doc.update(credit="Arbelaez, Maire, Fowlkes and Malik, IEEE TPAMI 33, 898-916 (2011).",
                   source_file_url=BSDS_URL, test_split_sha256=BSDS_TEST_DIGEST)
    with tempfile.NamedTemporaryFile(mode="w", dir=dest, delete=False, encoding="utf-8") as handle:
        temp = Path(handle.name)
        json.dump(doc, handle, indent=2, sort_keys=True)
        handle.write("\n")
    try:
        os.replace(temp, dest / "manifest.json")
    finally:
        temp.unlink(missing_ok=True)
    print(f"{suite}: prepared and verified {check_images(suite, args.output)} crops in {dest}", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, default=Path("data/study"), help="local prepared data root")
    parser.add_argument("--suite", choices=("all", *REAL_SUITES), default="all")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--bsds-archive", type=Path, help="original BSR_bsds500.tgz")
    group.add_argument("--bsds-test-dir", type=Path, help="directory containing the 200 unmodified test JPEGs")
    parser.add_argument("--mona-image", type=Path, help="original full-resolution C2RMF JPEG")
    args = parser.parse_args(argv)
    for suite in REAL_SUITES if args.suite == "all" else (args.suite,):
        prepare(suite, args)


if __name__ == "__main__":
    main()
