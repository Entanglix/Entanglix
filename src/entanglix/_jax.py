"""The JAX settings that the dynamiqs engine and the GRAPE solver share."""

import os
from pathlib import Path


def configured_jax():
    """JAX in double precision, with its compiled code kept on disk for later processes."""
    import jax

    jax.config.update("jax_enable_x64", True)
    if jax.config.jax_compilation_cache_dir is None:
        caches = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
        jax.config.update("jax_compilation_cache_dir", str(caches / "entanglix/jax"))
        # Otherwise JAX keeps only what took it more than a second.
        jax.config.update("jax_persistent_cache_min_compile_time_secs", 0)
    return jax
