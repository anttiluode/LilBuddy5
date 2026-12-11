"""LilBuddy5: LilBuddy with a gist brake, a Martinotti-like fatigue on what it keeps dwelling on.

    pip install -r requirements.txt
    python lilbuddy.py                 # opens http://127.0.0.1:7860 (GPU if there is one, else CPU)
    python lilbuddy.py --steps 6       # no web page: print 6 thoughts in the terminal, then stop
    python lilbuddy.py --fresh         # forget its past life (moves state/ to state_old_<time>/)
    python lilbuddy.py --public --host 0.0.0.0   # a shared LilBuddy: visitors talk, controls closed
    python lilbuddy.py --smoke         # tiny random model on CPU (plumbing only, no download)
    python lilbuddy.py --no_brake      # without the gist brake (LilBuddy2's behaviour)
    python measure.py                  # brake off vs on, unattended, scored for grooves and circles

First run downloads Qwen3-1.7B (about 3.4 GB) and LilBuddy's pack (130 MB, huggingface.co/Aluode/LilBuddyLenses).
"""
import argparse
import os
import threading
import time
import webbrowser

import torch

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pack", default="", help="a local pack file (default: download from the hub)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--dtype", default="auto", help="auto = bfloat16 on GPU, float32 on CPU")
    ap.add_argument("--state", default=os.environ.get("LILBUDDY_STATE") or os.path.join(HERE, "state"))
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--steps", type=int, default=0, help="terminal mode: this many thoughts, then stop")
    ap.add_argument("--no_browser", action="store_true")
    ap.add_argument("--fresh", action="store_true")
    ap.add_argument("--user", default="", help="name of the person talking to it (default: it does not know)")
    ap.add_argument("--public", action="store_true",
                    help="shared mode: visitors can talk to it but not change its controls; messages rate-limited")
    ap.add_argument("--light", action="store_true", help="shorter thoughts and context (automatic on CPU)")
    ap.add_argument("--no_brake", action="store_true", help="turn the gist brake off (it can be switched on the page)")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--research", action="store_true", help="enable only the recall sense")
    a = ap.parse_args()
    if a.dtype == "auto":
        a.dtype = "bfloat16" if a.device.startswith("cuda") else "float32"
    if a.smoke:
        a.device, a.dtype = "cpu", "float32"
        a.state = os.path.join(HERE, "state_smoke")
    if a.fresh and os.path.isdir(a.state):
        os.replace(a.state, a.state + time.strftime("_old_%Y%m%d_%H%M%S"))
    os.makedirs(os.path.dirname(os.path.abspath(a.state)), exist_ok=True)

    from buddy.brain import load, from_pack
    from buddy.mind import Mind, Config
    if a.smoke:
        from buddy import smoke
        model, tok, p = smoke.setup()
        brain = from_pack(p, model, tok)
    else:
        brain = load(a.pack, a.device, a.dtype)
    cfg = Config()
    cfg.senses = ("recall",) if a.research or a.smoke else ("recall", "clock", "ask_peer", "news")
    cfg.direct_tools = not (a.research or a.smoke)
    cfg.user = a.user
    cfg.brake = not a.no_brake
    if a.smoke:
        cfg.chunk, cfg.imagine, cfg.max_chunks, cfg.pace, cfg.reply_tokens = 10, 6, 3, 0.0, 12
    elif a.light or a.device == "cpu":                 # a CPU writes a few tokens a second: keep thoughts short
        cfg.chunk, cfg.imagine, cfg.notebook_tokens, cfg.reply_tokens, cfg.act_tokens = 32, 16, 400, 160, 70
        print("light mode: shorter thoughts and context")
    mind = Mind(brain, cfg, a.state)

    if a.steps:
        for _ in range(a.steps):
            mind.step()
            th = mind.thoughts[-1]
            print(f"\n[thread {th['thread']} | {th['kind']} | foreseen {th['presence_foreseen']} | push {th['gain']} "
                  f"| concepts {', '.join(th['concepts'][:5])}]")
            print("".join(t for t, _ in th["tokens"]))
        return

    from buddy.server import serve
    srv = serve(mind, host=a.host, port=a.port, public=a.public)
    url = f"http://127.0.0.1:{a.port}"
    mind.start()
    print(f"LilBuddy is awake: {url}   (Ctrl+C to put it to sleep; it remembers its life in {a.state})")
    if not a.no_browser and not a.public:
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        mind.stop()
        mind.save()
        srv.server_close()
        print("\nLilBuddy is asleep.")


if __name__ == "__main__":
    main()
