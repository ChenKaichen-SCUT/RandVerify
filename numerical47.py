"""Pinned source-only numerical and image-processing inputs. Do not run build scripts."""

import tarfile
from hashlib import sha256
from pathlib import Path

from svcomp43 import fetch

CACHE = Path(__file__).resolve().parent / "bench-out" / "num47"
ARCHIVES = {
    "kissfft": (
        "mborgerding/kissfft",
        "131.1.0",
        "76c1aac87ddb7258f34b08a13f0eebf9e53afa299857568346aa5c82bcafaf1a",
    ),
    "libfixmath": (
        "PetteriAimonen/libfixmath",
        "eb9220c57e477e822357e28f86c909f381a5e751",
        "8b234c9a52ce3c36d064e286b0613842665a9e73035f1ddcc1cab3de61aee1c8",
    ),
    "speexdsp": (
        "xiph/speexdsp",
        "SpeexDSP-1.2.1",
        "d17ca363654556a4ff1d02cc13d9eb1fc5a8642c90b40bd54ce266c3807b91a7",
    ),
    "libpng": (
        "pnggroup/libpng",
        "v1.6.47",
        "631a4c58ea6c10c81f160c4b21fa8495b715d251698ebc2552077e8450f30454",
    ),
    "stb": (
        "nothings/stb",
        "f0569113c93ad095470c54bf34a17b36646bbbb5",
        "4d05c96640ae3a8cbdafdad8d344b50ce610802f78aee80154acdb8e266282e0",
    ),
}


def project(key):
    repo, ref, digest = ARCHIVES[key]
    dest = CACHE / (key + ".tar.gz")
    CACHE.mkdir(exist_ok=True, parents=True)
    data = (
        dest.read_bytes()
        if dest.exists()
        else fetch(f"https://codeload.github.com/{repo}/tar.gz/{ref}")
    )
    if sha256(data).hexdigest() != digest:
        raise ValueError("unpaired release archive")
    if not dest.exists():
        dest.write_bytes(data)
    with tarfile.open(dest) as t:
        names = {n.name.split("/", 1)[1]: n for n in t if n.isfile() and "/" in n.name}

        def take(name):
            return t.extractfile(names[name]).read().decode("utf8")

        def top(prefix=""):
            return {
                name[len(prefix) :]: take(name)
                for name in sorted(names)
                if name.startswith(prefix)
                and "/" not in name[len(prefix) :]
                and name.endswith((".c", ".h"))
            }

        if key == "kissfft":
            return top(), ["FIXED_POINT=16"]
        if key == "libfixmath":
            return top("libfixmath/"), []
        if key == "libpng":
            files = top()
            del files["example.c"], files["pngtest.c"]
            files["pnglibconf.h"] = take("scripts/pnglibconf.h.prebuilt")
            return files, []
        if key == "speexdsp":
            files = {
                Path(n).name: take(n)
                for n in sorted(names)
                if n.startswith("libspeexdsp/") and (n.endswith((".h", "/resample.c")))
            }
            files["speex_resampler.h"] = take("include/speex/speex_resampler.h")
            files["resample.c"] = "#define RANDOM_PREFIX rv\n" + files["resample.c"]
            return files, ["OUTSIDE_SPEEX", "FIXED_POINT"]
        if key == "stb":
            return {
                "stb_image_resize2.h": take("stb_image_resize2.h"),
                "resize.c": '#define STB_IMAGE_RESIZE_IMPLEMENTATION\n#include "stb_image_resize2.h"\n',
            }, []
    raise ValueError(key)
