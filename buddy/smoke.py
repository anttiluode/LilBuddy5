"""A tiny random Qwen3, a word-level tokenizer and a pack made from it: plumbing checks on CPU, no meaning.
(The pack here uses the plain logit lens and a random rotation; the real pack comes from the J-lens.)"""
import re

import torch

TEXT = ("The ocean is deep and the forest is quiet. A cook stirs the soup while the stars turn over the mountains. "
        "Music fills the room, trains cross the valley, and the garden grows slowly in the rain. People talk, "
        "think, remember and ask each other about the weather, the river, the city and the sky.")


class FakeTok:
    """Every ' word', digit, punctuation mark and newline run is one token."""

    def __init__(self, vocab_size, seed_words=()):
        self.re = re.compile(r" ?[A-Za-z]+| ?\d| ?[^\sA-Za-z\d]|\s+")
        self.V = vocab_size
        self.s2i, self.i2s = {}, {}
        for w in seed_words:
            self._id(w)

    def _id(self, s):
        if s not in self.s2i:
            if len(self.s2i) < self.V:
                i = len(self.s2i)
                self.s2i[s] = i
                self.i2s[i] = s
            else:
                return hash(s) % self.V
        return self.s2i[s]

    def encode(self, s, add_special_tokens=False):
        return [self._id(p) for p in self.re.findall(s)]

    def decode(self, ids):
        return "".join(self.i2s.get(int(i), f"<{int(i)}>") for i in ids)

    def __len__(self):
        return self.V


def setup(seed=0, vocab=900, d=32, L=8, Hn=4):
    """(model, tok, pack dict)"""
    import transformers
    from .qwen import parts, resid_module, out_tensor
    torch.manual_seed(seed)
    cfg = transformers.Qwen3Config(vocab_size=vocab, hidden_size=d, intermediate_size=2 * d, num_hidden_layers=L,
                                   num_attention_heads=Hn, num_key_value_heads=Hn // 2,
                                   max_position_embeddings=2048, head_dim=d // Hn)
    model = transformers.Qwen3ForCausalLM(cfg).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    seeds = []
    for w in re.findall(r" ?[A-Za-z]+", TEXT):
        for s in (w if w.startswith(" ") else " " + w, w.strip()):
            if s not in seeds:
                seeds.append(s)
    tok = FakeTok(vocab, seeds)
    l_read, l_steer = round(0.54 * L), round(0.32 * L)
    ids = list(range(len(seeds)))
    _, _, _, norm, head = parts(model)
    V = head.weight[ids].float() * norm.weight.float()[None]

    def states(layer):
        st = {}
        hk = resid_module(model, layer).register_forward_hook(lambda m, i, o: st.__setitem__("h", out_tensor(o)[0]))
        model(input_ids=torch.tensor([tok.encode(TEXT)]))
        hk.remove()
        return st["h"].float()
    Hr, Hs = states(l_read), states(l_steer)
    S = Hr @ V.T
    sd = S.std(0)
    R, _ = torch.linalg.qr(torch.randn(d, d))
    pack = {"version": 1, "model": "smoke", "ids": ids, "words": [tok.decode([i]).strip() for i in ids],
            "V": V.half(), "mu": S.mean(0), "sd": sd.clamp_min(0.5 * sd.median()), "mu_read": Hr.mean(0),
            "hbar": float(Hs.norm(dim=-1).mean()), "R": R, "l_read": l_read, "l_steer": l_steer}
    return model, tok, pack
