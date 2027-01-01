"""Tool-calling turn for Neutrino-2. Runs inside Fermion's own Python environment.

`fermion generate` cannot declare tools, so llm_fermion runs this file instead when
a prompt involves them. It uses fermion._neutrino2 internals, which are not a public
API (written against fermion-research 0.3.46).

stdin:  one JSON object with messages, tools, max_tokens, temperature, effort
stdout: JSON lines, each {"text": ...}, {"tool_call": {...}} or {"error": ...}
"""

import json
import os
import sys


def run(request, emit):
    from fermion._neutrino2.brand import TOKENIZER_DIR
    from fermion._neutrino2.platform_check import (
        engine_kind,
        fit_ctx_to_cpu,
        fit_ctx_to_gpu,
    )
    from fermion._neutrino2.profiles import ensure_weights, resolve_effective_kv_and_ctx
    from fermion._neutrino2.runtime import ColliderRuntime, default_thinking_budget
    from fermion._neutrino2.server import (
        StreamParser,
        generate_with_tool_repair,
        make_tool_recover,
        tool_args_validator,
    )

    tools, effort = request["tools"], request["effort"]
    # Same setup as fermion._neutrino2.chat.run_cli_generate.
    kv_mode, max_seq = resolve_effective_kv_and_ctx(
        kv_arg=None, kv_mode_hidden=None, ctx_arg=None
    )
    kind = engine_kind()
    if kind == "cuda":
        max_seq = fit_ctx_to_gpu(max_seq, explicit=False)
    elif kind == "cpu":
        max_seq = fit_ctx_to_cpu(max_seq, explicit=False)
    spec = kind not in ("cpu", "vulkan")
    model_path, spec_path = ensure_weights(
        model_override=None, need_spec=spec, auto_download=True, for_cpu=kind == "cpu"
    )
    runtime = ColliderRuntime(
        model_path=model_path,
        tok_dir=TOKENIZER_DIR,
        max_seq=max_seq,
        spec_path=spec_path,
        enable_spec=spec,
        spec_mode="tree",
        kv_mode=kv_mode,
        quiet=True,
    )
    try:
        ids, prefix = runtime.tok.encode_messages_with_prefix(
            request["messages"], reasoning_effort=effort, tools=tools or None
        )
        if len(ids) >= runtime.max_seq:
            raise ValueError(
                f"the prompt is {len(ids):,} tokens; this context holds {runtime.max_seq:,}"
            )
        limit = min(request["max_tokens"], runtime.max_seq - len(ids))
        budget = 0 if effort == "none" else default_thinking_budget(limit, effort)
        parser = StreamParser(
            [],
            validate=tool_args_validator(tools) if tools else None,
            recover=make_tool_recover(tools) if tools else None,
        )
        options = {"sys_prefix_len": prefix, "tools_present": bool(tools)}
        for events, _ in generate_with_tool_repair(
            runtime, parser, ids, limit, request["temperature"], 0.95, budget, options
        ):
            for kind, value in events:
                if kind == "content":
                    emit({"text": value})
                elif kind == "tool_call":
                    emit({"tool_call": value["function"]})
                elif kind == "tool_call_partial":
                    raise ValueError("the answer ended inside a tool call")
    finally:
        runtime.close()


def main():
    # Keep the protocol stream clean: anything else printed to stdout goes to stderr.
    channel = os.fdopen(os.dup(1), "w", encoding="utf-8")
    os.dup2(2, 1)

    def emit(event):
        channel.write(json.dumps(event, ensure_ascii=False) + "\n")
        channel.flush()

    try:
        run(json.loads(sys.stdin.buffer.read()), emit)
    except (Exception, SystemExit) as exc:
        emit({"error": f"{type(exc).__name__}: {exc}"})
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
