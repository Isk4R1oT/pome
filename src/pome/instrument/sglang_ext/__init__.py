"""Injection package for SGLang's out-of-tree model hook.

Set SGLANG_EXTERNAL_MODEL_PACKAGE=pome.instrument.sglang_ext and SGLang's
model registry imports this package inside every model-loading process
(scheduler / TP workers, spawn-safe). The import applies the PoME capture
patches; the package intentionally ships no EntryClass models, so nothing
in the engine's model table changes.
"""

from pome.instrument import sglang_plugin

sglang_plugin.register()
