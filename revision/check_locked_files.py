"""Compares the code and protocols in this folder with the fingerprints checked before every stage of the CholecInstanceSeg
and Cataract-1K tests. protocols/README.md says how the list relates to the one of the lock."""
import hashlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROTOCOLS = {
    "prereg_grasp_locked.md": "4323dba0d6d5d4a858e5275f5f9740bd8605f42cf18b41ef95f671ea28531aa2",
    "prereg_ct20_locked.md": "a8f8cc1bba1961cb7b5f94c273afd0322261e73fd20f6dedbb54485c88aa6d05",
    "prereg_january_part1_locked.md": "1e99708155d95bb15de8c651ad2497ecdc3a731f8bf6c370ddcc061a729c2c03",
    "prereg_january_locked.md": "a67d66851a08398eb479046136918247e58194e83e59516cb1c0266650ecdcf4",
}


def fingerprint(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    lines = (HERE / "scripts/sprint3/january_code_sha256.txt").read_text().splitlines()
    locked = {name: digest for digest, name in (line.split() for line in lines)}
    locked.update({f"protocols/{name}": digest for name, digest in PROTOCOLS.items()})
    shipped = {name for name in locked if (HERE / name).exists()}
    changed = sorted(name for name in shipped if fingerprint(HERE / name) != locked[name])
    later = sorted(str(p.relative_to(HERE)) for folder in ("src", "scripts") for p in (HERE / folder).rglob("*")
                   if p.suffix in {".py", ".sh"} and str(p.relative_to(HERE)) not in locked)
    print(f"{len(shipped) - len(changed)} files are identical to the locked ones")
    print(f"changed: {changed or 'none'}")
    print(f"written after the lock: {later or 'none'}")
    print(f"missing: {sorted(set(locked) - shipped) or 'none'}")
    raise SystemExit(bool(changed or set(locked) - shipped))


if __name__ == "__main__":
    main()
