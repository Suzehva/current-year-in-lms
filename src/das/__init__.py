# pyvene 0.1.8 has no OLMo2 intervention mapping; add it before any DAS code runs.
from .pyvene_olmo2 import register_olmo2

register_olmo2()
