"""Let a UniProcExecutor subclass (tt-cohost's RemoteExecutor: one driver worker, synchronous calls)
pass the TT plugin's block-output check, which otherwise accepts only the uniproc backend by name."""
import sys
f = sys.argv[1]; s = open(f).read()
old = "            if distributed_executor_backend not in allowed_backends:\n                raise ValueError(\n                    \"Block-output models require the uniproc executor; \""
new = "            if distributed_executor_backend not in allowed_backends and not _ttdr_uniproc_like(distributed_executor_backend):\n                raise ValueError(\n                    \"Block-output models require the uniproc executor; \""
assert s.count(old) == 1, "plugin check not found"
s = s.replace(old, new) + '''

def _ttdr_uniproc_like(backend):
    """A UniProcExecutor subclass (tt-cohost's RemoteExecutor) counts as the uniproc executor."""
    try:
        from vllm.v1.executor.uniproc_executor import UniProcExecutor
        if isinstance(backend, str) and "." in backend:
            import importlib
            mod, _, name = backend.rpartition(".")
            backend = getattr(importlib.import_module(mod), name)
        return isinstance(backend, type) and issubclass(backend, UniProcExecutor)
    except Exception:
        return False
'''
open(f, "w").write(s)
print("patched", f)
