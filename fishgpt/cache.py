"""What each layer keeps between steps while generating.

Attention layers keep every past key and value (after RoPE). Gated DeltaNet layers keep only
a fixed-size memory per head plus the last few convolution inputs, which is why they don't
slow down as the text gets longer.
"""


class FishCache:
    def __init__(self, num_layers: int):
        self.layers: list[dict | None] = [None] * num_layers
        self.seq_len = 0  # tokens processed so far
