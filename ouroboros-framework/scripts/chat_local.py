#!/usr/bin/env python3
"""Terminal chat client for a local vLLM (OpenAI-compatible) server.

Tuned for Qwen3.5 (thinking-by-default) doing long math-olympiad style
reasoning: long <think> + long final answer, multi-turn without blowing the
context window, and no silent truncation.

Zero hard third-party deps: talks HTTP with stdlib `urllib`. Uses `tiktoken`
for token counting *if available*, otherwise falls back to a conservative
char/4 estimate. Nothing here restarts or touches the vLLM server.

Highlights
    * Streaming output (stream=True), thinking vs. final answer visually split.
    * Context-budget manager: prompt + max_tokens <= context window, oldest
      turns are dropped gracefully instead of 400-ing the server.
    * Multi-turn history keeps only the FINAL answer (no <think>), per the
      Qwen3.5 model-card best practice #4.
    * finish_reason=="length" is surfaced, with /continue to resume.
    * Slash commands: /help /clear /reset /exit /quit /tokens /save /system
      /multiline /continue /think.

Run:
    python scripts/chat_local.py                      # 9B qwen3.5-9b on :8100
    python scripts/chat_local.py --model qwen-122b --base-url http://127.0.0.1:8100/v1
    python scripts/chat_local.py --help
"""
import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request

# --- Qwen3.5 model-card defaults (thinking mode, general/competition) --------
# Best practice: thinking-mode general sampling; 81920 output for competition
# math. See the Qwen3.5 model card "Best Practices".
DEFAULTS = {
    "base_url": "http://127.0.0.1:8100/v1",
    "model": "qwen3.5-9b",
    "api_key": "EMPTY",
    "max_tokens": 81920,
    "temperature": 1.0,
    "top_p": 0.95,
    "top_k": 20,
    "min_p": 0.0,
    "presence_penalty": 1.5,
    "repetition_penalty": 1.0,
    "context_window": 65536,  # matches serve_local_model.sh MAX_LEN default
}


# --- ANSI colouring (auto-disabled when not a tty) ---------------------------
class C:
    enabled = sys.stdout.isatty()

    @classmethod
    def wrap(cls, code, text):
        if not cls.enabled:
            return text
        return f"\033[{code}m{text}\033[0m"

    @classmethod
    def dim(cls, t):
        return cls.wrap("2;37", t)      # dim grey -> thinking

    @classmethod
    def cyan(cls, t):
        return cls.wrap("36", t)

    @classmethod
    def green(cls, t):
        return cls.wrap("32", t)

    @classmethod
    def yellow(cls, t):
        return cls.wrap("33", t)

    @classmethod
    def red(cls, t):
        return cls.wrap("31", t)

    @classmethod
    def bold(cls, t):
        return cls.wrap("1", t)


# --- token counting ----------------------------------------------------------
try:
    import tiktoken  # type: ignore

    _ENC = tiktoken.get_encoding("cl100k_base")

    def count_tokens(text):
        return len(_ENC.encode(text or ""))

    _TOK_BACKEND = "tiktoken/cl100k_base (approx)"
except Exception:  # pragma: no cover - tiktoken optional
    def count_tokens(text):
        # Conservative: ~4 chars/token, round up, small floor per message.
        return max(1, (len(text or "") + 3) // 4)

    _TOK_BACKEND = "char/4 estimate"


def messages_tokens(messages):
    """Rough token count of a messages list (content + per-message overhead)."""
    total = 0
    for m in messages:
        total += count_tokens(m.get("content", "")) + 4  # role/formatting slack
    return total + 2


# --- server introspection ----------------------------------------------------
def probe_context_window(base_url, api_key, model, fallback):
    """Try GET /v1/models and read max_model_len; return fallback on failure."""
    req = urllib.request.Request(
        f"{base_url}/models",
        headers={"Authorization": f"Bearer {api_key}"},
        method="GET",
    )
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            data = json.loads(resp.read())
    except Exception:
        return fallback, False
    for entry in data.get("data", []):
        if entry.get("id") == model or model in (entry.get("id") or ""):
            for key in ("max_model_len", "max_context_length", "context_length"):
                val = entry.get(key)
                if isinstance(val, int) and val > 0:
                    return val, True
    # No explicit match; take the first entry's window if present.
    for entry in data.get("data", []):
        for key in ("max_model_len", "max_context_length", "context_length"):
            val = entry.get(key)
            if isinstance(val, int) and val > 0:
                return val, True
    return fallback, False


class Interrupted(Exception):
    """Raised to unwind out of a streaming loop on Ctrl-C."""


_OPEN, _CLOSE = "<think>", "</think>"


def _split_think(buf, in_think):
    """Incrementally classify streamed text as think vs. answer.

    Returns (in_think, remainder, events) where events is a list of
    (kind, text) with kind in {"think","answer"}. Keeps a small tail in
    `remainder` when a partial tag might be forming across chunk boundaries.
    """
    events = []
    while buf:
        tag = _CLOSE if in_think else _OPEN
        idx = buf.find(tag)
        if idx == -1:
            # Hold back a tail that could be the start of a split tag.
            keep = 0
            longest = max(len(_OPEN), len(_CLOSE))
            for k in range(1, longest):
                if buf[-k:] == tag[:k] or buf[-k:] == (_OPEN if in_think else _CLOSE)[:k]:
                    keep = k
            emit = buf[:len(buf) - keep] if keep else buf
            if emit:
                events.append(("think" if in_think else "answer", emit))
            return in_think, buf[len(buf) - keep:] if keep else "", events
        # Emit text before the tag, then toggle state and consume the tag.
        emit = buf[:idx]
        if emit:
            events.append(("think" if in_think else "answer", emit))
        buf = buf[idx + len(tag):]
        in_think = not in_think
    return in_think, "", events


def stream_chat(cfg, messages):
    """Stream /chat/completions.

    Yields ("think", chunk) / ("answer", chunk) tuples as text arrives, then a
    final ("finish", reason) tuple. Splits <think>...</think> on the fly so the
    caller can render reasoning and the final answer differently. Raises
    urllib.error.URLError on connection problems and Interrupted on Ctrl-C.
    """
    body = {
        "model": cfg["model"],
        "messages": messages,
        "stream": True,
        "max_tokens": cfg["max_tokens"],
        "temperature": cfg["temperature"],
        "top_p": cfg["top_p"],
        "presence_penalty": cfg["presence_penalty"],
        # Non-standard sampling + thinking toggle go through extra_body-style keys
        # which vLLM reads directly off the top-level JSON.
        "top_k": cfg["top_k"],
        "min_p": cfg["min_p"],
        "repetition_penalty": cfg["repetition_penalty"],
        "chat_template_kwargs": {"enable_thinking": cfg["enable_thinking"]},
    }
    payload = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(
        f"{cfg['base_url']}/chat/completions",
        data=payload,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {cfg['api_key']}",
        },
        method="POST",
    )
    in_think = False          # inside a <think> span?
    pending = ""              # buffer for split tag detection across chunks
    finish_reason = None
    resp = urllib.request.urlopen(req, timeout=cfg["timeout"])
    try:
        for raw in resp:
            line = raw.decode("utf-8", "replace").strip()
            if not line or not line.startswith("data:"):
                continue
            data = line[len("data:"):].strip()
            if data == "[DONE]":
                break
            try:
                obj = json.loads(data)
            except json.JSONDecodeError:
                continue
            choice = (obj.get("choices") or [{}])[0]
            if choice.get("finish_reason"):
                finish_reason = choice["finish_reason"]
            delta = choice.get("delta") or {}
            # vLLM with a reasoning-parser emits reasoning_content separately.
            rc = delta.get("reasoning_content")
            if rc:
                yield ("think", rc)
            piece = delta.get("content")
            if not piece:
                continue
            pending += piece
            in_think, pending, events = _split_think(pending, in_think)
            for kind, text in events:
                yield (kind, text)
        # Flush any trailing buffered text.
        if pending:
            yield (("think" if in_think else "answer"), pending)
    finally:
        resp.close()
    yield ("finish", finish_reason)


# --- context budget ----------------------------------------------------------
def fit_to_budget(cfg, system, history):
    """Trim oldest turns so prompt + max_tokens <= context window.

    Keeps the system message and drops from the OLDEST user/assistant turns
    first. Returns (messages, dropped_turns). Never raises: if even a single
    turn cannot fit, it still returns the newest turn and lets the caller warn.
    """
    budget = cfg["context_window"] - cfg["max_tokens"]
    # Always leave a little slack for the generation prompt / template tokens.
    budget = max(256, budget - 64)
    base = [system] if system else []
    dropped = 0
    trimmed = list(history)
    while trimmed:
        msgs = base + trimmed
        if messages_tokens(msgs) <= budget:
            return msgs, dropped
        # Drop the oldest turn (a user msg, and its paired assistant if present).
        trimmed.pop(0)
        dropped += 1
        if trimmed and trimmed[0].get("role") == "assistant":
            trimmed.pop(0)
    return base + trimmed, dropped


def render_stream(cfg, messages):
    """Consume stream_chat, print with think/answer styling, return result.

    Returns dict: {answer, thinking, finish_reason, interrupted}.
    """
    answer_parts, think_parts = [], []
    finish_reason = None
    interrupted = False
    printed_think_header = False
    printed_answer_header = False
    last_kind = None
    try:
        for kind, text in stream_chat(cfg, messages):
            if kind == "finish":
                finish_reason = text
                continue
            if kind == "think":
                if cfg["show_thinking"]:
                    if not printed_think_header:
                        sys.stdout.write(C.dim("[thinking]\n"))
                        printed_think_header = True
                    sys.stdout.write(C.dim(text))
                    sys.stdout.flush()
                think_parts.append(text)
                last_kind = "think"
            else:  # answer
                if last_kind == "think" and cfg["show_thinking"]:
                    sys.stdout.write("\n")
                if not printed_answer_header:
                    sys.stdout.write(C.green(C.bold("bot> ")))
                    printed_answer_header = True
                sys.stdout.write(text)
                sys.stdout.flush()
                answer_parts.append(text)
                last_kind = "answer"
    except KeyboardInterrupt:
        interrupted = True
        sys.stdout.write(C.yellow("\n[interrupted — partial output kept]\n"))
    sys.stdout.write("\n")
    sys.stdout.flush()
    return {
        "answer": "".join(answer_parts).strip(),
        "thinking": "".join(think_parts),
        "finish_reason": finish_reason,
        "interrupted": interrupted,
    }


# --- CLI ---------------------------------------------------------------------
def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description="Terminal chat client for a local vLLM server (Qwen3.5-tuned).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--base-url", default=os.environ.get("OURO_CHAT_BASE_URL", DEFAULTS["base_url"]))
    p.add_argument("--model", default=os.environ.get("OURO_CHAT_MODEL", DEFAULTS["model"]))
    p.add_argument("--api-key", default=os.environ.get("OURO_CHAT_API_KEY", DEFAULTS["api_key"]))
    p.add_argument("--max-tokens", type=int, default=DEFAULTS["max_tokens"],
                   help="Output budget. 81920 recommended for competition math.")
    p.add_argument("--context-window", type=int, default=None,
                   help="Override model context window (else probed from /v1/models).")
    p.add_argument("--temperature", type=float, default=DEFAULTS["temperature"])
    p.add_argument("--top-p", type=float, default=DEFAULTS["top_p"])
    p.add_argument("--top-k", type=int, default=DEFAULTS["top_k"])
    p.add_argument("--min-p", type=float, default=DEFAULTS["min_p"])
    p.add_argument("--presence-penalty", type=float, default=DEFAULTS["presence_penalty"])
    p.add_argument("--repetition-penalty", type=float, default=DEFAULTS["repetition_penalty"])
    p.add_argument("--system", default=None, help="Optional system prompt.")
    p.add_argument("--no-thinking", action="store_true",
                   help="Disable Qwen3.5 thinking mode (not recommended for math).")
    p.add_argument("--hide-thinking", action="store_true",
                   help="Keep thinking on, but do not print the <think> stream.")
    p.add_argument("--timeout", type=float, default=1800.0,
                   help="Per-request read timeout in seconds (long outputs are slow).")
    p.add_argument("--no-color", action="store_true", help="Disable ANSI colors.")
    return p.parse_args(argv)


def build_cfg(args):
    return {
        "base_url": args.base_url.rstrip("/"),
        "model": args.model,
        "api_key": args.api_key,
        "max_tokens": args.max_tokens,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "top_k": args.top_k,
        "min_p": args.min_p,
        "presence_penalty": args.presence_penalty,
        "repetition_penalty": args.repetition_penalty,
        "context_window": args.context_window or DEFAULTS["context_window"],
        "enable_thinking": not args.no_thinking,
        "show_thinking": not args.hide_thinking,
        "timeout": args.timeout,
    }


HELP_TEXT = """\
Commands:
  /help              show this help
  /clear  /reset     wipe conversation history (keeps system prompt)
  /tokens            show history token usage vs. context budget
  /save [path]       save the conversation to a file (default: chat_<ts>.md)
  /system [text]     view or set the system prompt (empty to view)
  /multiline         toggle multiline input (submit with a lone '.' or EOF)
  /continue          ask the model to continue a length-truncated answer
  /think             toggle whether the <think> stream is printed
  /exit   /quit      leave
Multiline mode: paste long olympiad problems, then a line with just '.' to send.
"""


def print_banner(cfg, probed):
    line = C.cyan("=" * 68)
    print(line)
    print(C.bold("  Local vLLM chat  ") + C.dim("(Qwen3.5-tuned, thinking-by-default)"))
    print(line)
    print(f"  base_url        : {cfg['base_url']}")
    print(f"  model           : {cfg['model']}")
    win_src = "probed" if probed else "default/override"
    print(f"  context window  : {cfg['context_window']}  ({win_src})")
    print(f"  max_tokens      : {cfg['max_tokens']}  "
          + C.dim(f"(prompt budget ~{max(0, cfg['context_window'] - cfg['max_tokens'])})"))
    print(f"  sampling        : temp={cfg['temperature']} top_p={cfg['top_p']} "
          f"top_k={cfg['top_k']} min_p={cfg['min_p']} "
          f"pres_pen={cfg['presence_penalty']} rep_pen={cfg['repetition_penalty']}")
    print(f"  thinking        : {'on' if cfg['enable_thinking'] else 'OFF'} "
          f"(display {'on' if cfg['show_thinking'] else 'hidden'})")
    print(f"  token counter   : {_TOK_BACKEND}")
    print(line)
    print("  Type /help for commands. Ctrl-C interrupts a generation.\n")


def read_input(multiline):
    """Read a user turn. In multiline mode collect until a lone '.' or EOF."""
    if not multiline:
        return input(C.cyan("you> "))
    print(C.cyan("you> ") + C.dim("(multiline; end with a single '.' on its own line)"))
    lines = []
    while True:
        line = input()
        if line.strip() == ".":
            break
        lines.append(line)
    return "\n".join(lines)


def save_conversation(system, history, path=None):
    if not path:
        path = f"chat_{time.strftime('%Y%m%d_%H%M%S')}.md"
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"# Local chat transcript — {time.strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        if system:
            f.write(f"**System:** {system.get('content','')}\n\n")
        for m in history:
            role = m.get("role", "?")
            f.write(f"## {role}\n\n{m.get('content','')}\n\n")
    return path


def token_report(cfg, system, history):
    used = messages_tokens(([system] if system else []) + history)
    win = cfg["context_window"]
    reserved = cfg["max_tokens"]
    free = win - reserved - used
    return (f"history≈{used} tok | reserved for output={reserved} | "
            f"window={win} | remaining prompt budget≈{max(0, free)}")


def generate(cfg, system, history):
    """Fit history to budget, stream a reply, print truncation warnings.

    Returns the render result dict, or None if the request failed.
    """
    msgs, dropped = fit_to_budget(cfg, system, history)
    if dropped:
        print(C.yellow(f"[context] dropped {dropped} oldest turn(s) to fit the "
                       f"window; use /clear to reset.\n"))
    if messages_tokens(msgs) > cfg["context_window"] - 64:
        print(C.yellow("[context] even the latest turn is near the window; "
                        "reply may be short. Consider /clear or a bigger "
                        "--context-window.\n"))
    try:
        result = render_stream(cfg, msgs)
    except urllib.error.URLError as e:
        print(C.red(f"[connection error] {getattr(e, 'reason', e)}\n"
                     f"  Is the server up at {cfg['base_url']}? "
                     f"Check: ./scripts/serve_local_model.sh status"))
        return None
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", "replace")[:500] if hasattr(e, "read") else ""
        print(C.red(f"[http {e.code}] {detail}"))
        return None
    if result["finish_reason"] == "length":
        print(C.yellow("[truncated] output hit the length limit "
                       f"(max_tokens={cfg['max_tokens']}). Use /continue to resume, "
                       "or restart with a larger --max-tokens."))
    return result


def main(argv=None):
    args = parse_args(argv)
    if args.no_color:
        C.enabled = False
    cfg = build_cfg(args)

    # Probe the real context window unless the user pinned one.
    probed = False
    if args.context_window is None:
        win, probed = probe_context_window(
            cfg["base_url"], cfg["api_key"], cfg["model"], DEFAULTS["context_window"])
        cfg["context_window"] = win

    print_banner(cfg, probed)

    system = {"role": "system", "content": args.system} if args.system else None
    history = []
    multiline = False

    while True:
        try:
            user = read_input(multiline)
        except EOFError:
            print()
            break
        except KeyboardInterrupt:
            print(C.dim("\n(use /exit to quit)"))
            continue
        if user is None:
            continue
        stripped = user.strip()
        if not stripped:
            continue

        # --- slash commands ---
        if stripped in ("/exit", "/quit"):
            break
        if stripped in ("/clear", "/reset"):
            history = []
            print(C.dim("[history cleared]\n"))
            continue
        if stripped == "/help":
            print(HELP_TEXT)
            continue
        if stripped == "/tokens":
            print(C.dim("[" + token_report(cfg, system, history) + "]\n"))
            continue
        if stripped == "/multiline":
            multiline = not multiline
            print(C.dim(f"[multiline {'on' if multiline else 'off'}]\n"))
            continue
        if stripped == "/think":
            cfg["show_thinking"] = not cfg["show_thinking"]
            print(C.dim(f"[thinking display {'on' if cfg['show_thinking'] else 'off'}]\n"))
            continue
        if stripped.startswith("/save"):
            parts = stripped.split(maxsplit=1)
            path = save_conversation(system, history, parts[1] if len(parts) > 1 else None)
            print(C.dim(f"[saved -> {path}]\n"))
            continue
        if stripped.startswith("/system"):
            parts = user.split(maxsplit=1)
            if len(parts) > 1 and parts[1].strip():
                system = {"role": "system", "content": parts[1].strip()}
                print(C.dim("[system prompt set]\n"))
            else:
                print(C.dim(f"[system] {system['content'] if system else '(none)'}\n"))
            continue
        if stripped == "/continue":
            if not history or history[-1].get("role") != "assistant":
                print(C.dim("[nothing to continue]\n"))
                continue
            history.append({"role": "user", "content": "Continue exactly where you left off."})
            result = generate(cfg, system, history)
            if result is None:
                history.pop()
                continue
            # Merge the continuation into the previous assistant answer.
            history.pop()  # remove the synthetic "continue" user turn
            if result["answer"]:
                history[-1]["content"] += result["answer"]
            continue

        # --- normal turn ---
        history.append({"role": "user", "content": user})
        result = generate(cfg, system, history)
        if result is None:
            history.pop()  # keep history clean on failure
            continue
        # Best practice #4: store only the FINAL answer, never <think>, in history.
        history.append({"role": "assistant", "content": result["answer"]})


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print()

