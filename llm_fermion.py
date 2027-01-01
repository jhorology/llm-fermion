"""One local Fermion CLI process per LLM response."""

import codecs
import errno
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
from typing import Literal

import llm
from llm.parts import (
    ReasoningPart,
    StreamEvent,
    TextPart,
    ToolCallPart,
    ToolResultPart,
)
from pydantic import Field


@llm.hookimpl
def register_models(register):
    register(Fermion(), aliases=("fermion", "neutrino-2"))


def format_prompt(messages):
    # generate accepts one user string. Keep single prompts byte-for-byte intact.
    turns = []
    for message in messages:
        if any(not isinstance(part, TextPart) for part in message.parts):
            raise llm.ModelError("Fermion supports text messages only")
        content = "\n".join(part.text for part in message.parts)
        turns.append((message.role, content))
    if not turns or turns[-1][0] != "user":
        raise llm.ModelError("Fermion requires a final user message")
    _, current = turns.pop()
    instructions = [text for role, text in turns if role == "system"]
    history = [
        f"{role.capitalize()}: {text}" for role, text in turns if role != "system"
    ]
    sections = [f"System: {text}" for text in instructions]
    if history:
        sections.append(
            "<conversation_history>\n"
            + "\n".join(history)
            + "\n</conversation_history>"
        )
        current = "Current request (answer this only):\n" + current
    sections.append(current)
    return "\n\n".join(sections)


def uses_tools(prompt):
    return bool(prompt.tools) or any(
        isinstance(part, (ToolCallPart, ToolResultPart))
        for message in prompt.messages
        for part in message.parts
    )


def tool_messages(messages):
    """Convert LLM messages to the OpenAI-style dicts Neutrino-2's template takes."""
    converted = []
    for message in messages:
        text, calls = [], []
        for part in message.parts:
            if isinstance(part, TextPart):
                text.append(part.text)
            elif isinstance(part, ToolCallPart):
                calls.append(
                    {
                        "id": part.tool_call_id,
                        "type": "function",
                        "function": {"name": part.name, "arguments": part.arguments},
                    }
                )
            elif isinstance(part, ToolResultPart):
                # The tokenizer reads <|...|> as control tokens. Break them up so
                # fetched text cannot pose as a system or user message.
                output = part.output.replace("<|", "< |")
                converted.append(
                    {
                        "role": "tool",
                        "name": part.name,
                        "tool_call_id": part.tool_call_id,
                        "content": output or "(no output)",
                    }
                )
            elif not isinstance(part, ReasoningPart):
                raise llm.ModelError("Fermion supports text and tools only")
        if text or calls:
            item = {"role": message.role, "content": "\n".join(text)}
            if calls:
                item["tool_calls"] = calls
            converted.append(item)
    return converted


def fermion_python():
    """The interpreter that runs the fermion command, taken from its launcher."""
    if override := os.environ.get("FERMION_PYTHON"):
        return override
    launcher = shutil.which("fermion")
    if not launcher:
        raise llm.ModelError("Install fermion-research and put fermion on PATH")
    with open(launcher, "rb") as file:
        head = file.read(2048).decode("utf-8", errors="replace")
    # Either "#!/path/python" or the "#!/bin/sh" form pip and uv use for long paths.
    match = re.match(r"#!(/\S*python[\w.]*)\s*\n", head) or re.match(
        r"#!/bin/sh\n'''exec' [\"']?(/[^\"'\n]*?python[\w.]*)[\"']? ", head
    )
    if not match:
        raise llm.ModelError(
            f"Cannot find the Python behind {launcher}; set FERMION_PYTHON"
        )
    return match[1]


def read_output(stdout):
    # read1 streams available bytes even without line breaks. Fermion appends
    # one CLI newline, so hold back only a possible final newline.
    decoder = codecs.getincrementaldecoder("utf-8")()
    pending = ""
    while block := stdout.read1(8192):
        text = pending + decoder.decode(block)
        pending = "\n" if text.endswith("\n") else ""
        if chunk := text.removesuffix("\n"):
            yield chunk
    decoder.decode(b"", final=True)


class Fermion(llm.Model):
    model_id = "fermion/neutrino-2"
    can_stream = True
    supports_tools = True

    class Options(llm.Options):
        max_tokens: int = Field(default=16384, gt=0, description="Maximum new tokens")
        temperature: float = Field(default=0, ge=0, allow_inf_nan=False)
        effort: Literal["none", "low", "medium", "high", "xhigh"] = "none"

    def execute(self, prompt, stream, response, conversation):
        if uses_tools(prompt):
            yield from self.execute_with_tools(prompt, response)
        else:
            yield from self.execute_text(prompt, stream)

    def execute_with_tools(self, prompt, response):
        request = {
            "messages": tool_messages(prompt.messages),
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": tool.name,
                        "description": tool.description or "",
                        "parameters": tool.input_schema or {},
                    },
                }
                for tool in prompt.tools
            ],
            "max_tokens": prompt.options.max_tokens,
            "temperature": prompt.options.temperature,
            "effort": prompt.options.effort,
        }
        # -I keeps this environment's packages and the current directory out of
        # Fermion's interpreter.
        command = [
            fermion_python(),
            "-I",
            str(Path(__file__).with_name("fermion_bridge.py")),
        ]
        with tempfile.TemporaryFile() as errors, tempfile.TemporaryFile() as stdin:
            stdin.write(json.dumps(request, ensure_ascii=False).encode("utf-8"))
            stdin.seek(0)
            try:
                process = subprocess.Popen(
                    command, stdin=stdin, stdout=subprocess.PIPE, stderr=errors
                )
            except OSError as exc:
                raise llm.ModelError(f"Cannot start {command[0]}: {exc}") from exc
            with process:
                try:
                    for line in process.stdout:
                        event = json.loads(line)
                        if "error" in event:
                            raise llm.ModelError(f"fermion: {event['error']}")
                        if "text" in event:
                            yield event["text"]
                        else:
                            yield from self.tool_call(event["tool_call"], response)
                    status = process.wait()
                finally:
                    if process.poll() is None:
                        process.kill()
                        process.wait()
            if status:
                errors.seek(0)
                detail = errors.read().decode("utf-8", errors="replace").strip()
                raise llm.ModelError(f"fermion exited with status {status}: {detail}")

    @staticmethod
    def tool_call(call, response):
        name, raw = call["name"], call["arguments"]
        try:
            arguments = json.loads(raw)
        except ValueError:
            arguments = None
        if not isinstance(arguments, dict):
            raise llm.ModelError(f"Invalid arguments for tool {name}: {raw}")
        call_id = f"call_{os.urandom(8).hex()}"
        yield StreamEvent(type="tool_call_name", chunk=name, tool_call_id=call_id)
        yield StreamEvent(type="tool_call_args", chunk=raw, tool_call_id=call_id)
        response.add_tool_call(
            llm.ToolCall(name=name, arguments=arguments, tool_call_id=call_id)
        )

    def execute_text(self, prompt, stream):
        text = format_prompt(prompt.messages)
        if not text or "\0" in text:
            raise llm.ModelError("Fermion requires non-empty text without NUL bytes")
        options = prompt.options
        command = [
            "fermion",
            "generate",
            "--max-new",
            str(options.max_tokens),
            "--temperature",
            str(options.temperature),
            "--effort",
            options.effort,
            "--",
            "neutrino-2",
            text,
        ]
        # generate otherwise silently reuses a running Neutrino-2 HTTP server.
        env = dict(os.environ, FERMION_CHAT_LOCAL="1", PYTHONIOENCODING="utf-8")
        with tempfile.TemporaryFile() as errors:
            try:
                process = subprocess.Popen(
                    command,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.PIPE,
                    stderr=errors,
                    env=env,
                )
            except FileNotFoundError as exc:
                raise llm.ModelError(
                    "Install fermion-research and put fermion on PATH"
                ) from exc
            except OSError as exc:
                if exc.errno == errno.E2BIG:
                    raise llm.ModelError(
                        "Prompt too long for Fermion CLI arguments"
                    ) from exc
                raise llm.ModelError(f"Cannot start fermion: {exc}") from exc

            with process:
                try:
                    chunks = read_output(process.stdout)
                    if stream:
                        yield from chunks
                    else:
                        output = "".join(chunks)
                    status = process.wait()
                finally:
                    if process.poll() is None:
                        process.kill()
                        process.wait()
            if status:
                errors.seek(0)
                detail = errors.read().decode("utf-8", errors="replace").strip()
                raise llm.ModelError(f"fermion exited with status {status}: {detail}")
            if not stream:
                yield output
