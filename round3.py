"""Paired recall intervention. Both arms can choose recall and have identical gates."""
import argparse
import json
import tempfile
from pathlib import Path
import numpy as np
import torch
from buddy.brain import from_pack, load
from buddy.circles import score
from buddy.mind import Mind, Config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=2)
    parser.add_argument("--thoughts", type=int, default=120)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.thoughts < 4 or args.thoughts > 300 or args.seeds < 1:
        parser.error("use 4–300 thoughts and at least one seed")
    if args.smoke:
        from buddy.smoke import setup
        model, tok, pack = setup()
        brain = from_pack(pack, model, tok)
    else:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        brain = load("", device, "bfloat16" if device == "cuda" else "float32")
    root = Path("results")
    root.mkdir(exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix="round3_", dir=root))
    for seed in range(args.seeds):
        for enabled in (False, True):
            cfg = Config()
            cfg.speak, cfg.senses, cfg.apply_recall = False, ("recall",), enabled
            if args.smoke:
                cfg.chunk, cfg.imagine = 10, 6
            torch.manual_seed(seed)
            arm = out / f"seed{seed}_recall{int(enabled)}"
            mind = Mind(brain, cfg, str(arm))
            for _ in range(args.thoughts):
                mind.step()
            gists = torch.stack(mind.gists).numpy()
            np.save(arm / "prechoice.npy", gists)
            stats = score(gists)["centred"]["tau0.5"]
            stats["returns_per_switch"] = stats["returns"] / max(1, stats["switches"])
            stats["recall_votes_won"] = sum(t.get("observation", {}).get("source") == "recall" for t in mind.thoughts)
            stats["recalls_delivered"] = sum(t.get("observation", {}).get("status") == "ok" for t in mind.thoughts)
            (arm / "score.json").write_text(json.dumps(stats, indent=2))
            print(arm, stats, flush=True)


if __name__ == "__main__":
    main()
