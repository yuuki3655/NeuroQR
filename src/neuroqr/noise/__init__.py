"""Channel noise models for simulating optical / print reading errors."""

from neuroqr.noise.channel import inject_bit_flips, inject_spatial_burst

__all__ = ["inject_bit_flips", "inject_spatial_burst"]
