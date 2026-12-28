"""Exercises the LLM stage end to end on a tiny random Qwen3, so no weights are downloaded."""
import numpy as np
import pytest
import torch

pytest.importorskip("peft")
transformers = pytest.importorskip("transformers")

from tokenizers import Tokenizer, models, pre_tokenizers, trainers  # noqa: E402

from research.esci import llm  # noqa: E402

DATA = [("red shoe", ["blue hat", "red shoe", "red sock"], np.array([0, 1, 0.1], "float32")),
        ("usb cable", ["usb cable", "hdmi cable", "lamp"], np.array([1, 0.1, 0], "float32"))]


@pytest.fixture
def scorer():
    torch.manual_seed(0)
    t = Tokenizer(models.WordLevel(unk_token="[UNK]"))
    t.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
    text = [llm.PREFIX, llm.SUFFIX, llm.TASK, "yes no Instruct Query Document"]
    text += [q + " " + " ".join(d) for q, d, _ in DATA]
    t.train_from_iterator(text, trainers.WordLevelTrainer(special_tokens=["[PAD]", "[UNK]"]))
    tok = transformers.PreTrainedTokenizerFast(tokenizer_object=t, pad_token="[PAD]",
                                               unk_token="[UNK]")
    cfg = transformers.Qwen3Config(vocab_size=len(tok), hidden_size=64, intermediate_size=128,
                                   num_hidden_layers=2, num_attention_heads=4,
                                   num_key_value_heads=2, head_dim=16)
    return llm.Scorer(llm.add_lora(transformers.Qwen3ForCausalLM(cfg)), tok)


def test_padding_does_not_change_scores(scorer):
    scorer.eval()
    short, long = "red shoe", "red shoe " * 20
    with torch.no_grad():
        together = scorer(["red shoe"] * 2, [short, long])
        alone = torch.cat([scorer(["red shoe"], [short]), scorer(["red shoe"], [long])])
    assert torch.allclose(together, alone, atol=1e-4)


@pytest.mark.parametrize("loss", ["pointwise", "listwise", "dpo", "grpo"])
def test_each_loss_overfits_and_only_lora_moves(scorer, loss):
    frozen = {n: p.clone() for n, p in scorer.named_parameters() if not p.requires_grad}
    llm.train(scorer, DATA, loss, steps=150, lr=1e-2, lists_per_step=2, log=0)
    assert np.nanmean(llm.evaluate(scorer, DATA)) > 0.99
    assert all(torch.equal(p, frozen[n]) for n, p in scorer.named_parameters() if n in frozen)


def test_subsample_keeps_a_best_product():
    g = np.zeros(40, "float32")
    g[17] = 1
    for s in range(20):
        _, d, h = llm.subsample(("q", list(range(40)), g), 8, np.random.default_rng(s))
        assert len(set(d)) == 8 and h.max() == 1
