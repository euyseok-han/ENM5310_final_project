"""Load CelebA / CelebAMask-HQ attribute annotation files and look up by filename.

Recognised layouts (whitespace-separated):
  * list_attr_celeba.txt / CelebAMask-HQ-attribute-anno.txt
      line 1: optional integer count
      line 2 (or 1): attribute names including Male, Attractive, ...
      rest:  ``000001.jpg  -1  1  ...``  or  ``0.jpg 1 -1 ...``
"""
import os

ATTR_FILENAMES = (
    "CelebAMask-HQ-attribute-anno.txt",
    "list_attr_celeba.txt",
    os.path.join("Anno", "list_attr_celeba.txt"),
    os.path.join("CelebAMask-HQ", "CelebAMask-HQ-attribute-anno.txt"),
)


def _is_header(parts):
    if not parts:
        return False
    if parts[0].lower().endswith((".jpg", ".png", ".jpeg")):
        return False
    try:
        int(parts[0])
        return False
    except ValueError:
        return any(c.isalpha() for c in "".join(parts))


def load_attr_file(path):
    """Return (names, table) where table[key] = {attr: int(+1|-1)} and key is a filename/stem."""
    names, rows = None, []
    with open(path, encoding="utf-8") as f:
        for raw in f:
            parts = raw.split()
            if not parts or parts[0].startswith("#"):
                continue
            if names is None:
                if len(parts) == 1:
                    try:
                        int(parts[0])
                        continue          # leading count line
                    except ValueError:
                        pass
                if _is_header(parts):
                    names = parts
                    continue
                raise ValueError(f"{path}: could not find an attribute-name header")
            fname, vals = parts[0], parts[1:]
            if len(vals) < len(names):
                continue
            rec = {names[i]: int(vals[i]) for i in range(len(names))}
            rows.append((fname, rec))
    table = {}
    for fname, rec in rows:
        for key in _keys_for(fname):
            table[key] = rec
    return names, table


def _keys_for(fname):
    base = os.path.basename(fname)
    stem, ext = os.path.splitext(base)
    keys = {fname, base, stem, base.lower(), stem.lower()}
    if stem.isdigit():
        keys.add(str(int(stem)))
        keys.add(f"{int(stem)}.jpg")
        keys.add(f"{int(stem):06d}.jpg")
        keys.add(f"{int(stem):06d}")
    return keys


def lookup(table, path):
    """Return the attr dict for an image path/filename, or None."""
    if not table:
        return None
    base = os.path.basename(path)
    stem, _ = os.path.splitext(base)
    for key in (base, stem, path, base.lower(), stem.lower()):
        if key in table:
            return table[key]
    if stem.isdigit():
        k = str(int(stem))
        for key in (k, f"{k}.jpg", f"{int(stem):06d}.jpg", f"{int(stem):06d}"):
            if key in table:
                return table[key]
    return None


def gender_of(rec):
    """'male' / 'female' / None from a CelebA attr record (Male +1 = male)."""
    if not rec or "Male" not in rec:
        return None
    return "male" if rec["Male"] == 1 else "female"


def find_attr_file(explicit=None, *roots):
    """Return the first existing attr file, or None.

    If `explicit` is given and exists, it wins. If it is a relative path that
    does not exist in cwd, also search `roots` and their parents for that
    basename (so CelebAMask-HQ-attribute-anno.txt is found inside CelebAMask-HQ/).
    """
    if explicit:
        if os.path.isfile(explicit):
            return explicit
        # search roots for the basename or the relative path as given
        basenames = [os.path.basename(explicit), explicit]
        seen = set()
        folders = []
        for root in list(roots) + [os.getcwd()]:
            if not root:
                continue
            cur = os.path.abspath(root)
            for _ in range(4):
                if cur not in seen:
                    seen.add(cur)
                    folders.append(cur)
                parent = os.path.dirname(cur)
                if parent == cur:
                    break
                cur = parent
        tried = [os.path.abspath(explicit)]
        for folder in folders:
            for name in basenames + list(ATTR_FILENAMES):
                cand = name if os.path.isabs(name) else os.path.join(folder, name)
                tried.append(cand)
                if os.path.isfile(cand):
                    return cand
        raise FileNotFoundError(
            f"--attr-file not found: {explicit}. Tried: " + ", ".join(tried[:12])
            + ". The usual path is CelebAMask-HQ\\CelebAMask-HQ-attribute-anno.txt"
        )
    seen = set()
    candidates = []
    for root in roots:
        if not root:
            continue
        root = os.path.abspath(root)
        cur = root
        for _ in range(4):
            if cur not in seen:
                seen.add(cur)
                candidates.append(cur)
            parent = os.path.dirname(cur)
            if parent == cur:
                break
            cur = parent
    cwd = os.path.abspath(os.getcwd())
    if cwd not in seen:
        candidates.append(cwd)
    for folder in candidates:
        for name in ATTR_FILENAMES:
            p = os.path.join(folder, name)
            if os.path.isfile(p):
                return p
    return None
