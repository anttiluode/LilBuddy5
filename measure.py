"""Does the gist brake turn grooves into circles? LilBuddy thinks on its own, unattended, with the brake off and on,
from the same fresh start and the same random seeds, and each run is scored (buddy/circles.py).

    python measure.py                         # 2 seeds x (brake off, brake on) x 120 thoughts; GPU: about 40 min
    python measure.py --thoughts 60 --seeds 1 # quicker
    python measure.py --smoke                 # plumbing check, tiny random model
    python measure.py --rescore results/measure_<time>_gists.npz   # score a saved run again (no model needed)

Prediction (FieldAndTheNeuron D4): with the brake on, fewer and shorter grooves, more returns to earlier topics,
and returns go preferably to topics similar to the one it left (order percentile above 0.5).
Writes results/measure_<time>.json and the thoughts' gists to results/measure_<time>_gists.npz.
"""
import argparse
import json
import os
import shutil
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--thoughts", type=int, default=120)
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--pack", default="")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--rescore", default="")
    a = ap.parse_args()
    from buddy.circles import score
    if a.rescore:
        z = np.load(a.rescore)
        runs = [{"seed": int(k.split("_")[0][4:]), "brake": k.endswith("1"), "score": score(z[k])} for k in z.files]
        return report(runs, a, None)
    from buddy.brain import load, from_pack
    from buddy.mind import Mind, Config
    if a.smoke:
        from buddy import smoke
        model, tok, p = smoke.setup()
        brain = from_pack(p, model, tok, say=lambda s: None)
    else:
        brain = load(a.pack, a.device, "bfloat16" if a.device.startswith("cuda") else "float32")
    work = os.path.join(HERE, "state_measure")
    runs, gists = [], {}
    for seed in range(a.seeds):
        for brake in (False, True):
            cfg = Config()
            cfg.brake, cfg.speak, cfg.pace = brake, False, 0.0
            if a.smoke:
                cfg.chunk, cfg.imagine, cfg.max_chunks, cfg.reply_tokens = 10, 6, 3, 12
            elif a.device == "cpu":
                cfg.chunk, cfg.imagine, cfg.notebook_tokens = 32, 16, 400
            d = os.path.join(work, f"seed{seed}_brake{int(brake)}")
            shutil.rmtree(d, ignore_errors=True)
            torch.manual_seed(seed)
            mind = Mind(brain, cfg, d, say=lambda s: None)
            t0 = time.time()
            for i in range(a.thoughts):
                mind.step()
                if (i + 1) % 20 == 0:
                    print(f"  seed {seed} brake {'on ' if brake else 'off'}: {i + 1}/{a.thoughts} thoughts "
                          f"({time.time() - t0:.0f} s)", flush=True)
            texts = ["".join(t for t, _ in th["tokens"]) for th in mind.thoughts]
            G = torch.stack(mind.gists).numpy()
            gists[f"seed{seed}_brake{int(brake)}"] = G
            sc = score(G, texts)
            sc["brake_share"] = round(sum(1 for th in mind.thoughts if th.get("brake")) / max(len(mind.thoughts), 1), 3)
            sc["threads"] = len(mind.threads)
            runs.append({"seed": seed, "brake": brake, "score": sc})
            print(f"seed {seed} brake {'on ' if brake else 'off'}: {json.dumps(sc)}", flush=True)
    report(runs, a, gists)


def report(runs, a, gists):
    def get(sc, path):
        for k in path:
            sc = None if sc is None else sc.get(k)
        return sc

    def avg(brake, path):
        vals = [get(r["score"], path) for r in runs if r["brake"] == brake]
        vals = [v for v in vals if v is not None]
        return None if not vals else round(sum(vals) / len(vals), 3)
    rows = [("CENTRED (what changes)", None),
            ("  mean sameness", ("centred", "mean_sameness")),
            ("  groove share (same > 0.5)", ("centred", "groove_share")),
            ("  longest groove (same > 0.4)", ("centred", "longest_groove")),
            ("  topics (tau 0.5)", ("centred", "tau0.5", "topics")),
            ("  switches", ("centred", "tau0.5", "switches")),
            ("  returns", ("centred", "tau0.5", "returns")),
            ("  mean dwell", ("centred", "tau0.5", "mean_dwell")),
            ("  order percentile (0.5 = none)", ("centred", "tau0.5", "order_percentile")),
            ("RAW", None),
            ("  mean sameness", ("mean_sameness",)), ("  groove share (same > 0.9)", ("groove_share",)),
            ("  topics (tau 0.8)", ("tau0.8", "topics")), ("  returns", ("tau0.8", "returns")),
            ("TEXT AND BRAKE", None),
            ("  distinct 4-grams", ("distinct_4grams",)), ("  brake used (share)", ("brake_share",))]
    print(f"\n{'':34s}{'brake off':>12s}{'brake on':>12s}")
    summary, section = {}, ""
    for name, path in rows:
        if path is None:
            print(name)
            section = name.split()[0].lower()
            continue
        off, on = avg(False, path), avg(True, path)
        summary[f"{section}: {name.strip()}"] = {"off": off, "on": on}
        print(f"{name:34s}{str(off):>12s}{str(on):>12s}")
    if gists is None:
        return
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    stem = os.path.join(HERE, "results", time.strftime("measure_%Y%m%d_%H%M"))
    with open(stem + ".json", "w") as f:
        json.dump({"args": vars(a), "runs": runs, "summary": summary}, f, indent=1)
    np.savez_compressed(stem + "_gists.npz", **gists)
    print(f"\nwrote {stem}.json and {stem}_gists.npz")


if __name__ == "__main__":
    main()
