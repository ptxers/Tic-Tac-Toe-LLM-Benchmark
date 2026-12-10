"""No-forfeit variants (copied from the phone harness): a GBNF grammar only lets the model name an empty
square, so it cannot forfeit. Direct answers, or capped thinking followed by a grammar-forced answer."""
import random, re, time

import ttt


class LegalAgent(ttt.Agent):
    board = "." * 9

    def complete(self, prompt, n, temperature, seed):
        digits = " | ".join(f'"{i+1}"' for i in ttt.empties(self.board))
        return self.post("/completion", {"prompt": prompt, "n_predict": n, "temperature": temperature,
                                         "seed": seed, "cache_prompt": True,
                                         "grammar": f'root ::= [ \\n]? [ \\n]? ({digits})'})


class ThinkLegalAgent(LegalAgent):
    def chat(self, messages, temperature, seed):
        t0 = time.time()
        prompt = self.prompt_for(messages)
        d = self.post("/completion", {"prompt": prompt, "n_predict": max(16, self.cap - 12), "temperature": 0.6,
                                      "seed": seed, "cache_prompt": True})
        text, tm = d.get("content") or "", d.get("timings") or {}
        closer = {"tags": "</think>", "gemma": "<channel|>", "prompt": None, "spark": "</think>"}[self.style]
        natural = bool(closer and closer in text)
        thought = text.split(closer)[0] if natural else text
        tail = "\n" + (closer + "\n\n" if closer else "\n") + "Move: "
        digits = " | ".join(f'"{i+1}"' for i in ttt.empties(self.board))
        d2 = self.post("/completion", {"prompt": prompt + thought + tail, "n_predict": 4, "temperature": 0.0,
                                       "seed": seed, "cache_prompt": True, "grammar": f"root ::= {digits}"})
        t2 = d2.get("timings") or {}
        return {"content": (d2.get("content") or "").strip(), "think_tail": thought[-300:], "forced": not natural,
                "finish": d.get("stop_type"), "gen_n": (tm.get("predicted_n") or 0) + (t2.get("predicted_n") or 0),
                "gen_ms": (tm.get("predicted_ms") or 0) + (t2.get("predicted_ms") or 0),
                "prompt_total": d.get("tokens_evaluated"), "wall_s": round(time.time() - t0, 3)}


def play(agent, g, cond, cap=0, on_move=None):
    """ttt.play_game without retries or forfeits (every reply is legal by construction)."""
    me = "X" if g % 2 == 0 else "O"
    opp = ttt.other(me)
    rng = random.Random(ttt.OPP_SEED + g)
    board, turn, last_opp = "." * 9, "X", None
    plies, moves, chat = [], [], [{"role": "system", "content": ttt.system_prompt(me)}]
    t_start = time.time()
    while ttt.winner(board) is None:
        if turn == opp:
            i = rng.choice(ttt.empties(board))
            board = ttt.place(board, i, opp)
            last_opp = i + 1
            plies.append([opp, i + 1])
        else:
            if cond == "history":
                msgs = chat + [{"role": "user", "content": ttt.turn_prompt(board, me, last_opp)}]
            else:
                msgs = [chat[0], {"role": "user", "content": ttt.turn_prompt(board, me)}]
            agent.board = board
            r = agent.chat(msgs, 0.0, g * 100 + len(moves) * 10)
            found = re.search(r"[1-9]", r["content"])
            sq = int(found.group()) if found else None
            if sq is None or board[sq - 1] != ".":
                raise RuntimeError(f"grammar did not give a legal square: {r['content']!r}")
            r.update(parsed=sq, legal=True)
            rec = {"n": len(moves) + 1, "board": board, "move": sq, "attempts": [r]}
            rec.update(ttt.analyse(board, me, sq - 1))
            moves.append(rec)
            chat = msgs + [{"role": "assistant", "content": str(sq)}]
            board = ttt.place(board, sq - 1, me)
            plies.append([me, sq])
            if on_move:
                on_move(rec)
        turn = ttt.other(turn)
    w = ttt.winner(board)
    return {"game": g, "cond": cond, "cap": cap, "legal_only": True, "agent_mark": me,
            "result": "draw" if w == "draw" else "win" if w == me else "loss",
            "agent_moves": len(moves), "plies": plies, "final": board, "moves": moves,
            "secs": round(time.time() - t_start, 2), "t_start": t_start}
