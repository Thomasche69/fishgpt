import pytest
import torch

PROMPTS = [
    "The quick brown fox jumps over the lazy dog. In 1969, Apollo 11",
    "def fibonacci(n):\n    \"\"\"Return the n-th Fibonacci number.\"\"\"\n",
    "Fish breathe by passing water over their gills, where",
]

# Long enough to cross the 64-token chunk boundary inside the DeltaNet kernel several times.
PARAGRAPH = (
    "Salmon are born in freshwater streams, spend most of their adult lives in the ocean, and "
    "then return to the very stream where they hatched in order to spawn. Scientists believe "
    "they find their way home using a combination of the Earth's magnetic field and their "
    "sense of smell, which lets them recognise the particular chemistry of their birth stream. "
    "The journey upstream is exhausting: many salmon stop eating once they enter fresh water, "
    "and they must leap waterfalls and dodge bears along the way. After spawning, most Pacific "
    "salmon die, and their bodies feed the forest and the next generation of fish."
)


MTP_TEXTS = [
    PARAGRAPH,
    "import torch\n\ndef train(model, loader, optimizer):\n    model.train()\n    for batch in loader:\n"
    "        optimizer.zero_grad()\n        loss = model(batch).loss\n        loss.backward()\n"
    "        optimizer.step()\n    return loss.item()\n",
    "The French Revolution began in 1789 with the storming of the Bastille. Over the following decade, "
    "France abolished its monarchy, declared a republic, and executed King Louis XVI. The period ended "
    "with the rise of Napoleon Bonaparte, who seized power in 1799.",
    "To make a simple tomato sauce, warm olive oil in a pan, add sliced garlic and cook until fragrant. "
    "Pour in a can of crushed tomatoes, season with salt and a pinch of sugar, and simmer for twenty "
    "minutes, stirring now and then.",
    "Photosynthesis converts light energy into chemical energy. In the chloroplasts, chlorophyll absorbs "
    "sunlight, which drives the splitting of water molecules and releases oxygen as a by-product.",
]


@pytest.fixture(scope="session")
def qwen_path():
    from fishgpt.load_qwen import download

    try:
        return download()
    except Exception as e:  # no network and nothing cached
        pytest.skip(f"Qwen3.5-0.8B weights unavailable: {e}")


@pytest.fixture(scope="session")
def tokenizer(qwen_path):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(qwen_path)


@pytest.fixture(scope="session")
def ours(qwen_path):
    from fishgpt.load_qwen import load_qwen

    return load_qwen(qwen_path)


@pytest.fixture(scope="session")
def reference(qwen_path):
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(qwen_path, dtype=torch.float32)  # "auto" would load bf16
    return model.eval()


@pytest.fixture
def fast_reference_conv(monkeypatch):
    """Speed up the reference's short convolution for long generation runs.

    PyTorch's CPU path for a one-filter-per-channel convolution runs channel by channel on a
    Mac (about 10 s per generated token here). This swaps the reference's two convolution
    helpers for the same sums done directly. Only the generation check uses it; the
    layer-by-layer check runs the reference untouched, and test_model.py pins
    causal_depthwise_conv to F.conv1d.
    """
    import torch.nn.functional as F
    import transformers.models.qwen3_5.modeling_qwen3_5 as hf

    from fishgpt.layers import causal_depthwise_conv

    def act(out, activation):
        return F.silu(out) if activation == "silu" else out

    def conv_fn(hidden_states, weight, bias=None, activation=None, **kwargs):
        x = F.pad(hidden_states.to(weight.dtype), (weight.shape[-1] - 1, 0))
        out = causal_depthwise_conv(x, weight.unsqueeze(1))
        out = out if bias is None else out + bias[:, None]
        return act(out, activation).to(hidden_states.dtype)

    def conv_update(hidden_states, conv_state, weight, bias=None, activation=None):
        seq_len, state_len = hidden_states.shape[-1], conv_state.shape[-1]
        new = torch.cat([conv_state, hidden_states], dim=-1).to(weight.dtype)
        conv_state.copy_(new[:, :, -state_len:])
        out = causal_depthwise_conv(new, weight.unsqueeze(1))[:, :, -seq_len:]
        out = out if bias is None else out + bias[:, None]
        return act(out, activation).to(hidden_states.dtype)

    monkeypatch.setattr(hf, "causal_conv1d_fn", conv_fn)
    monkeypatch.setattr(hf, "causal_conv1d_update", conv_update)
