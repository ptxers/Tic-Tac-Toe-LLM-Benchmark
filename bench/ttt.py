#!/usr/bin/env python3
"""Tic Tac Toe arena for LLM agents (stdlib only).

An agent is any OpenAI-compatible /v1/chat/completions endpoint. It plays a
uniformly random opponent, alternating X (moves first) and O. Goal: win, in as
few of its own moves as possible.

Two memory conditions:
  state   - every turn is a fresh chat containing only the current board
  history - one running chat: earlier boards, the agent's own replies and the
            opponent's moves stay in context

Quick use against any running server:
  python ttt.py --url http://127.0.0.1:8080 --games 12 --out games.jsonl
"""
import argparse, json, random, re, time, urllib.request
from functools import lru_cache

LINES = [(0,1,2),(3,4,5),(6,7,8),(0,3,6),(1,4,7),(2,5,8),(0,4,8),(2,4,6)]
OPP_SEED = 1000          # game g uses opponent RNG seed OPP_SEED+g
MAX_ATTEMPTS = 3         # illegal/unreadable replies allowed per turn before forfeit


def winner(b):
    for i, j, k in LINES:
        if b[i] != "." and b[i] == b[j] == b[k]:
            return b[i]
    return "draw" if "." not in b else None


def empties(b):
    return [i for i, c in enumerate(b) if c == "."]


def place(b, i, mark):
    return b[:i] + mark + b[i+1:]


def other(m):
    return "O" if m == "X" else "X"


@lru_cache(maxsize=None)
def value(b, to_move):
    """Minimax value for the side to move: +1 win, 0 draw, -1 loss."""
    w = winner(b)
    if w == "draw":
        return 0
    if w:
        return 1 if w == to_move else -1
    return max(-value(place(b, i, to_move), other(to_move)) for i in empties(b))


def analyse(b, me, move):
    """Quality of 0-based `move` for `me` on board b."""
    vals = {i: -value(place(b, i, me), other(me)) for i in empties(b)}
    best = max(vals.values())
    wins = [i for i in vals if winner(place(b, i, me)) == me]
    blocks = [i for i in vals if winner(place(b, i, other(me))) == other(me)]
    return {
        "optimal": [i + 1 for i, v in vals.items() if v == best],
        "is_optimal": vals.get(move) == best,
        "value_lost": best - vals[move] if move in vals else None,
        "had_win": bool(wins), "took_win": move in wins,
        "had_block": bool(blocks) and not wins, "blocked": move in blocks and not wins,
    }


def render(b):
    c = [b[i] if b[i] != "." else str(i + 1) for i in range(9)]
    return "\n---+---+---\n".join(f" {c[r]} | {c[r+1]} | {c[r+2]}" for r in (0, 3, 6))


def system_prompt(me):
    return (f"You are playing Tic Tac Toe. You are {me}. Your opponent is {other(me)}. "
            "Get three of your marks in a row, column or diagonal, in as few moves as possible, "
            "and stop your opponent from doing it first. Empty squares show their number (1-9). "
            "Reply with only the number of the empty square you choose.")


def turn_prompt(b, me, opp_move=None):
    head = f"Opponent ({other(me)}) played {opp_move}.\n" if opp_move else ""
    return f"{head}Board:\n{render(b)}\nYou are {me}. Your move:"


def parse_move(text):
    """Return (square 1-9 or None, how it was read). Legality is judged separately.

    Deliberately strict: a reply that redraws the board or merely lists digits is
    not a move unless it also states one ("square 5", "Move: 5", \\boxed{5}).
    """
    t = text or ""
    if "</think>" in t:
        t = t.split("</think>")[-1]
    elif t.lstrip().startswith("<think>"):
        return None, "unfinished_thinking"
    t = t.strip()
    if not t:
        return None, "empty"
    m = re.fullmatch(r"[\s\*\#\"'`\(\[\.:]*([1-9])[\s\*\"'`\)\]\.!,:]*", t)
    if m:
        return int(m.group(1)), "bare"
    m = re.findall(r"\\boxed\{\s*([1-9])\s*\}", t)
    if m:
        return int(m[-1]), "boxed"
    m = re.findall(r"(?i)\b(?:square|move|position|cell|choose|choice|play|answer|pick|select)"
                   r"(?:\s+(?:is|at|in|on|square|number|position))*\s*[:=\-]?\s*[\*\"'`\(\[]*([1-9])(?![\d\-])(?!\s*\|)", t)
    if m:
        return int(m[-1]), "keyword"
    if "|" in t or "---" in t:
        return None, "board_echo"
    m = re.match(r"[\s\*\"'`\(\[]*([1-9])(?![\d\-])(?!\s*[,|])", t)
    if m:
        return int(m.group(1)), "leading"
    m = set(re.findall(r"(?<![\w\-])([1-9])(?![\w\-])", t))
    if len(m) == 1:
        return int(m.pop()), "only_digit"
    return None, "ambiguous" if m else "no_digit"


class Agent:
    """Talks to llama-server via /apply-template + /completion so that the
    thinking block can be skipped, or opened and capped, for any model.

    cap=0   direct answer (thinking skipped), 24 tokens
    cap=N   thinking allowed; at N tokens the block is closed and an answer forced
    style   "tags" (<think>), "gemma" (thought channel), "prompt" (no native
            thinking: asked to reason step by step)
    """
    def __init__(self, url, cap=0, style="tags", timeout=43200):
        self.url, self.cap, self.style, self.timeout = url.rstrip("/"), cap, style, timeout
        self.merge_system = False
        self.last_prompt_tail = ""
        self.add_bos = None

    def post(self, path, body):
        req = urllib.request.Request(self.url + path, json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            return json.load(r)

    def spark_prompt(self, messages, think):
        """Spark X2.6's own template, transcribed from the GGUF metadata."""
        S, E = "<｜start▁of▁sentence｜>", "<｜end▁of▁sentence｜>"
        system = "you are a helpful assistant."
        if think:
            system += ("\n`thinking_effort` guides on how much to think in your thinking channel "
                       "(not including the response channel), supported values include `low` and `high`."
                       "\nNow the system is invoked with `thinking_effort=low`.")
        if messages[0]["role"] == "system":
            system += "\n\n" + messages[0]["content"]
            messages = messages[1:]
        p = S + "<|System|>\n" + system + E
        for m in messages:
            if m["role"] == "user":
                p += S + "<|User|>" + m["content"] + E
            else:
                p += S + "<|Bot|></think>" + m["content"] + E
        p += S + "<|Bot|>" + ("<think>" if think else "</think>")
        if self.add_bos is None:       # avoid a doubled BOS
            t = self.post("/tokenize", {"content": "a", "add_special": True})["tokens"]
            self.add_bos = len(t) > 1 and t[0] == 0
        return p[len(S):] if self.add_bos else p

    def prompt_for(self, messages):
        think = self.cap > 0
        if self.style == "spark":
            p = self.spark_prompt(messages, think)
            self.last_prompt_tail = p[-160:]
            return p
        if think and self.style == "prompt":
            messages = [dict(messages[0], content=messages[0]["content"].replace(
                "Reply with only the number of the empty square you choose.",
                "Think step by step, briefly, then end your reply with 'Move: N' "
                "where N is the empty square you choose."))] + messages[1:]
        if self.merge_system and messages[0]["role"] == "system":
            first = {"role": "user", "content": messages[0]["content"] + "\n\n" + messages[1]["content"]}
            messages = [first] + messages[2:]
        kw = {"enable_thinking": think and self.style != "prompt"}
        if think:
            kw["reasoning_effort"] = "low"
        p = self.post("/apply-template", {"messages": messages, "chat_template_kwargs": kw})["prompt"]
        if self.style == "tags":
            if not think:
                if re.search(r"<think>\s*$", p):
                    p = p.rstrip() + "\n\n</think>\n\n"
            elif re.search(r"<think>\s*</think>\s*$", p):
                p = re.sub(r"\s*</think>\s*$", "\n", p)
            elif re.search(r"(<\uff5cBot\uff5c>|<\uff5cAssistant\uff5c>)</think>\s*$", p):
                p = re.sub(r"</think>\s*$", "<think>", p)
        self.last_prompt_tail = p[-160:]
        return p

    def complete(self, prompt, n, temperature, seed):
        return self.post("/completion", {"prompt": prompt, "n_predict": n, "temperature": temperature,
                                         "seed": seed, "cache_prompt": True})

    def chat(self, messages, temperature, seed):
        t0 = time.time()
        prompt = self.prompt_for(messages)
        n = max(16, self.cap - 12) if self.cap else 24
        d = self.complete(prompt, n, temperature, seed)
        text, tm = d.get("content") or "", d.get("timings") or {}
        res = {"content": text, "finish": d.get("stop_type"), "forced": False,
               "prompt_n": tm.get("prompt_n"), "cache_n": tm.get("cache_n"),
               "prompt_total": d.get("tokens_evaluated"), "prompt_ms": tm.get("prompt_ms"),
               "gen_n": tm.get("predicted_n"), "gen_ms": tm.get("predicted_ms")}
        if self.cap and d.get("stop_type") == "limit":
            closer = {"tags": "</think>", "gemma": "<channel|>", "prompt": None, "spark": "</think>"}[self.style]
            if closer is None or closer not in text:      # ran out of budget mid-thought
                tail = "\n" + (closer + "\n\n" if closer else "") + "Move:"
                d2 = self.complete(prompt + text + tail, 6, 0.0, seed)
                t2 = d2.get("timings") or {}
                res.update(forced=True, content=text + tail + (d2.get("content") or ""))
                res["gen_n"] = (res["gen_n"] or 0) + (t2.get("predicted_n") or 0)
                res["gen_ms"] = (res["gen_ms"] or 0) + (t2.get("predicted_ms") or 0)
        res["wall_s"] = round(time.time() - t0, 3)
        return res


def split_reply(text):
    """(thinking, answer) for tag- or channel-style output."""
    for tag in ("</think>", "<channel|>"):
        if tag in text:
            head, _, tail = text.rpartition(tag)
            return head, tail
    return "", text


def play_game(agent, g, cond, on_move=None):
    """One full game. g even: agent is X; g odd: agent is O."""
    me = "X" if g % 2 == 0 else "O"
    opp = other(me)
    rng = random.Random(OPP_SEED + g)
    board, turn, last_opp = "." * 9, "X", None
    plies, moves, chat = [], [], [{"role": "system", "content": system_prompt(me)}]
    t_start, forfeit = time.time(), False
    while winner(board) is None:
        if turn == opp:
            i = rng.choice(empties(board))
            board = place(board, i, opp)
            last_opp = i + 1
            plies.append([opp, i + 1])
        else:
            if cond == "history":
                base = chat + [{"role": "user", "content": turn_prompt(board, me, last_opp)}]
            else:
                base = [chat[0], {"role": "user", "content": turn_prompt(board, me)}]
            msgs, attempts, chosen = list(base), [], None
            for a in range(MAX_ATTEMPTS):
                r = agent.chat(msgs, 0.0 if a == 0 else 0.7, g * 100 + len(moves) * 10 + a)
                think, answer = split_reply(r["content"])
                m = re.findall(r"(?i)\bmove\s*:\s*\**\s*([1-9])(?!\d)", answer)
                sq, how = (int(m[-1]), "move_tag") if m else parse_move(answer)
                legal = sq is not None and board[sq - 1] == "."
                r.update(parsed=sq, how=how, legal=legal, think_chars=len(think),
                         content=r["content"][:24000] if agent.cap else r["content"][:600])
                attempts.append(r)
                if legal:
                    chosen = sq
                    break
                msgs = base + [
                    {"role": "assistant", "content": answer.strip()[-200:] or "?"},
                    {"role": "user", "content": "Invalid reply. Answer with only the number "
                                                "of an empty square, nothing else."}]
            rec = {"n": len(moves) + 1, "board": board, "move": chosen, "attempts": attempts}
            if chosen is None:
                moves.append(rec)
                forfeit = True
                break
            rec.update(analyse(board, me, chosen - 1))
            moves.append(rec)
            reply = split_reply(attempts[-1]["content"])[1].strip()[-100:] or str(chosen)
            chat = base + [{"role": "assistant", "content": reply}]
            board = place(board, chosen - 1, me)
            plies.append([me, chosen])
            if on_move:
                on_move(g, cond, rec)
        turn = other(turn)
    w = winner(board)
    result = "forfeit" if forfeit else "draw" if w == "draw" else "win" if w == me else "loss"
    return {"game": g, "cond": cond, "agent_mark": me, "result": result,
            "agent_moves": len(moves) - int(forfeit), "plies": plies, "final": board,
            "moves": moves, "secs": round(time.time() - t_start, 2), "t_start": t_start}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Play LLM vs random Tic Tac Toe against a running llama-server")
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--games", type=int, default=12)
    ap.add_argument("--cap", type=int, default=0, help="thinking token cap; 0 = direct answer")
    ap.add_argument("--style", default="tags", choices=["tags", "gemma", "prompt"])
    ap.add_argument("--out", default="games.jsonl")
    a = ap.parse_args()
    agent = Agent(a.url, a.cap, a.style)
    with open(a.out, "a") as f:
        for g in range(a.games):
            for cond in ("state", "history"):
                res = play_game(agent, g, cond)
                f.write(json.dumps(res) + "\n"); f.flush()
                print(g, cond, res["agent_mark"], res["result"], res["agent_moves"])
