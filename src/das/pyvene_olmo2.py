"""Register OLMo2 with pyvene.

pyvene 0.1.8 (the newest on PyPI, and what requirements.txt pins) ships an
intervention mapping for OLMo *v1* only: `type_to_dimension_mapping` contains
`OlmoForCausalLM` but not `Olmo2ForCausalLM`. Every model in Figure 4 and in the
subspace controls is OLMo2, so `pv.IntervenableModel(...)` raised

    KeyError: <class 'transformers.models.olmo2.modeling_olmo2.Olmo2ForCausalLM'>

before any subspace could be trained. The original `time_das` code called
`pyvene.create_olmo2(...)`, a factory that does not exist in any released pyvene,
so that work must have run against a source checkout that is not on PyPI.

OLMo2's HF module tree is identical to OLMo's at every anchor point pyvene names
(`model.layers[i].self_attn.{q,k,v,o}_proj`, `model.layers[i].mlp{,.act_fn}`) --
the two architectures differ only in where the norms sit, which none of these
anchors touch. So we reuse OLMo's mapping verbatim rather than inventing one.
Only `block_output` is actually intervened on by this repo (src/das/base.py:267,
src/das/half_year.py:213).

Importing `src.das` applies this; it is a no-op if a future pyvene adds OLMo2.
"""

from pyvene.models.intervenable_modelcard import (
    type_to_dimension_mapping,
    type_to_module_mapping,
)
from pyvene.models.olmo.modelings_intervenable_olmo import (
    olmo_lm_type_to_dimension_mapping,
    olmo_lm_type_to_module_mapping,
)


def register_olmo2() -> bool:
    """Teach pyvene about Olmo2ForCausalLM. Returns True if it was added."""
    try:
        from transformers.models.olmo2.modeling_olmo2 import Olmo2ForCausalLM
    except ImportError:  # transformers too old to have OLMo2 at all
        return False

    if Olmo2ForCausalLM in type_to_module_mapping:
        return False

    type_to_module_mapping[Olmo2ForCausalLM] = dict(olmo_lm_type_to_module_mapping)
    type_to_dimension_mapping[Olmo2ForCausalLM] = dict(olmo_lm_type_to_dimension_mapping)
    return True
