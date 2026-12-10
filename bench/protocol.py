"""How big the benchmark is: every game count in one place (protocol.json), with one knob to rescale all of them.

  scale 1    the published protocol (12 games per condition direct, 6 decisive games at 256 tokens, 4 at 4096, ...)
  scale 0.5  half the games everywhere (a quick look)
  scale 2    twice the games (tighter confidence intervals)

The scale comes from the TTT_SCALE environment variable or a runner's --scale flag. TTT_PROTOCOL points at another json
file with the same keys. Counts are rounded and never go below 1. Games have fixed numbers, seeds and seats, so a smaller
run is a prefix of a bigger one: re-running at a bigger scale only plays the extra games.
"""
import json, math, os

HERE = os.path.dirname(os.path.abspath(__file__))


def load(scale=None):
    base = json.load(open(os.environ.get("TTT_PROTOCOL") or os.path.join(HERE, "protocol.json"), encoding="utf-8"))
    if scale is None:
        scale = float(os.environ.get("TTT_SCALE") or 1)
    n = lambda x: max(1, int(math.floor(x * scale + 0.5)))
    return {"scale": scale, "games": n(base["games"]), "think_temperature": base["think_temperature"],
            "decisive": {int(c): n(v) for c, v in base["think_decisive"].items()},
            "conds": {int(c): list(v) for c, v in base["think_conds"].items()},
            "nofail_games": {int(c): n(v) for c, v in base["nofail_think_games"].items()}}


def fingerprint(cfg):
    return json.dumps(cfg, sort_keys=True)


def is_done(path, cfg):
    """A `done` marker counts only for the protocol it was written under (an empty legacy marker means scale 1)."""
    if not os.path.exists(path):
        return False
    text = open(path, encoding="utf-8").read().strip()
    return text == fingerprint(cfg) if text else cfg["scale"] == 1


def mark_done(path, cfg):
    with open(path, "w", encoding="utf-8") as f:
        f.write(fingerprint(cfg))
