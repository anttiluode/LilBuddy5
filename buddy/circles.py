"""Scoring a run of thoughts: grooves (staying on one gist) against circles (leaving and coming back).

Everything is computed from the thoughts' gists (mean read-layer state minus the baseline, one vector per thought):

    sameness        cosine of each gist with the previous one (as on the page)
    groove          share of thoughts with sameness above 0.9, and the longest run above 0.85
    topics          online clustering: a gist joins the nearest topic if its cosine with the topic's centre is above
                    tau, else it starts a new topic. The run becomes a sequence of topic ids.
    switches        how often the topic changes; dwell = mean run length on one topic
    returns         switches INTO a topic seen before: going round, not only onward
    order           for each return, how similar the topic it came back to is to the one it left, as a percentile
                    among all the topics it could have gone to (0.5 = no preference; FieldAndTheNeuron D4 predicts
                    above 0.5: the next thought is the one the field already half-supports)

Two views. RAW uses the gists as they are. CENTRED first subtracts the run's mean gist: all of LilBuddy's gists share
one big direction (its notebook's tone), which made every raw thought ~0.77 alike to the next, hid a plain groove
(a whole page about "communication" in different words scored as no groove at all), and flooded the topics. The
centred view sees what changes from thought to thought, which is what a groove or a circle is.
"""
import numpy as np


def _unit(x):
    x = np.asarray(x, dtype=np.float64)
    return x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-12)


def sameness(gists):
    U = _unit(gists)
    return (U[1:] * U[:-1]).sum(1)


def longest_run(mask):
    best = cur = 0
    for m in mask:
        cur = cur + 1 if m else 0
        best = max(best, cur)
    return best


def topics(gists, tau):
    """Online clustering. Returns (sequence of topic ids, centres)."""
    U = _unit(gists)
    cents, counts, seq = [], [], []
    for u in U:
        if cents:
            c = _unit(np.array(cents))
            sims = c @ u
            j = int(sims.argmax())
            if sims[j] >= tau:
                counts[j] += 1
                cents[j] = cents[j] + (u - cents[j]) / counts[j]
                seq.append(j)
                continue
        cents.append(u.copy())
        counts.append(1)
        seq.append(len(cents) - 1)
    return np.array(seq), _unit(np.array(cents))


def score_topics(seq, cents):
    switches, returns, order, seen = 0, 0, [], {int(seq[0])} if len(seq) else set()
    runs, cur = [], 1
    for a, b in zip(seq[:-1], seq[1:]):
        if a == b:
            cur += 1
            continue
        runs.append(cur)
        cur = 1
        switches += 1
        if b in seen:
            returns += 1
            others = [x for x in seen if x != a]
            if len(others) >= 2:
                sims = {x: float(cents[a] @ cents[x]) for x in others}
                below = sum(1 for x in others if sims[x] < sims[b])
                ties = sum(1 for x in others if sims[x] == sims[b]) - 1
                order.append((below + 0.5 * ties) / (len(others) - 1))
        seen.add(int(b))
    runs.append(cur)
    return {"topics": int(len(cents)), "switches": switches, "returns": returns,
            "return_share": round(returns / max(switches, 1), 3), "mean_dwell": round(float(np.mean(runs)), 2),
            "order_percentile": None if not order else round(float(np.mean(order)), 3), "n_order": len(order)}


def distinct4(texts):
    if not texts:
        return None
    words = " ".join(texts).split()
    grams = [tuple(words[i:i + 4]) for i in range(len(words) - 3)]
    return round(len(set(grams)) / max(len(grams), 1), 3)


def score(gists, texts=(), taus=(0.7, 0.8), c_taus=(0.4, 0.5)):
    gists = np.asarray(gists, dtype=np.float64)
    s = sameness(gists) if len(gists) > 1 else np.zeros(0)
    out = {"thoughts": int(len(gists)), "mean_sameness": round(float(s.mean()), 3) if len(s) else None,
           "groove_share": round(float((s > 0.9).mean()), 3) if len(s) else None,
           "longest_groove": longest_run(s > 0.85), "distinct_4grams": distinct4(texts)}
    for tau in taus:
        seq, cents = topics(gists, tau)
        out[f"tau{tau}"] = score_topics(seq, cents)
    if len(gists) > 2:
        C = gists - gists.mean(0, keepdims=True)
        sc = sameness(C)
        cen = {"mean_sameness": round(float(sc.mean()), 3), "groove_share": round(float((sc > 0.5).mean()), 3),
               "longest_groove": longest_run(sc > 0.4)}
        for tau in c_taus:
            seq, cents = topics(C, tau)
            cen[f"tau{tau}"] = score_topics(seq, cents)
        out["centred"] = cen
    return out
