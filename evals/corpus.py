import hashlib
from pathlib import Path


def corpus_version(corpus_dir: Path) -> str:
    """Short hash of the corpus, so a run record says which documents it was scored on."""
    digest = hashlib.sha256()
    for path in sorted(corpus_dir.rglob("*.md")):
        digest.update(path.relative_to(corpus_dir).as_posix().encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()[:12]
