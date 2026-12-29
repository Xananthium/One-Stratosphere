"""Use the bundled GGUF implementation unless an explicit gguf-py reference is requested."""
import os
import sys
from pathlib import Path


def gguf_lib():
    own = os.environ.get("STRATA_GGUF_PY")
    if own:
        if not (Path(own) / "gguf").is_dir():
            sys.exit("STRATA_GGUF_PY=%s does not hold a `gguf` package" % own)
        if own not in sys.path:
            sys.path.insert(0, own)
        import gguf
        return gguf
    here = str(Path(__file__).resolve().parent)
    if here not in sys.path:
        sys.path.insert(0, here)
    import strata_gguf
    return strata_gguf
