"""Run with python tests/test_commands.py. Script only the proposed output tokens."""
import sys
import tempfile
import time
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from buddy import smoke, world
from buddy.commands import command
from buddy.gen import generate
from buddy.brain import from_pack
from buddy.mind import Mind, Config

assert command("I could write /news here.", final=True) is None
assert command("```\n/news\n```\n") is None
assert command("/newspaper", final=True) is None
assert command("[clock]")[0] == "clock"
assert command("/peer Why do", final=False) is None
assert command("/peer Why snow?\n")[1] == "Why snow?"

model, tok, pack = smoke.setup()
brain = from_pack(pack, model, tok)
cfg = Config()
cfg.direct_tools, cfg.senses, cfg.speak = True, ("clock", "news", "ask_peer"), False
mind = Mind(brain, cfg, tempfile.mkdtemp())
mind.foresight = False
real_generate = generate


def scripted(text):
    def run(b, ids, n, **kwargs):
        sequence = iter(tok.encode(text))
        def forward(model, x, past):
            logits = torch.full((1, 1, len(tok)), -1e6)
            logits[0, 0, next(sequence) if past is not None else 0] = 100
            return SimpleNamespace(logits=logits), True
        with patch("buddy.gen.fwd", forward):
            return real_generate(b, ids, n, **kwargs)
    return run


with patch("buddy.mind.generate", scripted("/news\nInvented headline")), patch.object(world, "headline", return_value="Host headline") as fetch:
    mind._reply("Please check the news")
    assert mind.chat[-1]["text"] == "news: Host headline"
    mind._think()
    assert fetch.call_count == 1
    assert mind.thoughts[-1]["command"] == "news"
    assert "cooling down" in mind.thoughts[-1]["command_result"]
    assert "Invented headline" not in mind.notebook

assert "permission is off" in mind._run_command("look", "")
mind.eye_until = time.monotonic() + 15
assert "requested" in mind._run_command("look", "") and mind.look_pending
print("Direct chat, notebook, interruption, cooldown and camera checks passed")
