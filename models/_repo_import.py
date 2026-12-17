"""Import code from a cloned detector repo (models/DEIM, models/DEIMv2) in isolation.

DEIM and DEIMv2 both ship a top-level package called ``engine``. Importing both in one process
would make the second import silently reuse the first repo's ``engine``. ``repo_imports`` puts one
repo first on sys.path, hides any other cached ``engine`` modules while the block runs, and restores
them afterwards. Objects built inside the block keep working after it exits.
"""

import sys
from contextlib import contextmanager

_PACKAGE = "engine"


def _engine_modules():
    return [k for k in sys.modules if k == _PACKAGE or k.startswith(_PACKAGE + ".")]


@contextmanager
def repo_imports(repo_dir):
    repo_dir = str(repo_dir)
    saved = {k: sys.modules.pop(k) for k in _engine_modules()}
    sys.path.insert(0, repo_dir)
    try:
        yield
    finally:
        sys.path.remove(repo_dir)
        for k in _engine_modules():
            del sys.modules[k]
        sys.modules.update(saved)
