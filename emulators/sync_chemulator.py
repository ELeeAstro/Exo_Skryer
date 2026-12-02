"""Compare an upstream Chemulator checkout with the copy bundled in emulators/chemulator.

    python emulators/sync_chemulator.py /path/to/chemulator

Prints the upstream commit, whether the default model changed, and a diff of model.py and
emulator.py against the bundled copy. Nothing is modified: apply changes by hand, keep the
layer padding, then update the commit and md5 in the bundled README.md / __init__.py and check
that the padded model matches the unpadded one (``model.PAD_MULTIPLE = 0``).
"""
import difflib
import hashlib
import subprocess
import sys
from pathlib import Path

BUNDLED = Path(__file__).resolve().parent / "chemulator"


def md5(path):
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


def main(checkout):
    up = Path(checkout).expanduser().resolve()
    src = up / "src" / "chemulator"
    if not src.is_dir():
        raise SystemExit(f"{src} not found: pass the root of a Chemulator git checkout")
    try:
        commit = subprocess.run(["git", "-C", str(up), "log", "-1", "--format=%h %ad %s", "--date=short"],
                                capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        commit = "unknown (not a git checkout)"
    print(f"upstream: {commit}")
    bundled_ver = next((l for l in (BUNDLED / "__init__.py").read_text().splitlines()
                        if l.startswith("UPSTREAM_COMMIT")), "?")
    print(f"bundled:  {bundled_ver}")

    a, b = md5(src / "models" / "default.npz"), md5(BUNDLED / "models" / "default.npz")
    print(f"default.npz: {'unchanged' if a == b else f'CHANGED (upstream {a}, bundled {b})'}")

    for name in ("model.py", "emulator.py"):
        diff = list(difflib.unified_diff((BUNDLED / name).read_text().splitlines(),
                                         (src / name).read_text().splitlines(),
                                         f"bundled/{name}", f"upstream/{name}", lineterm=""))
        print(f"\n===== {name}: {len(diff)} diff lines (bundled -> upstream; padding changes are expected)")
        print("\n".join(diff))


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    main(sys.argv[1])
