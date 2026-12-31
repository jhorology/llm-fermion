"""One local Fermion CLI process per LLM response."""

import codecs
import errno
import os
import subprocess
import tempfile
from typing import Literal

import llm
from llm.parts import TextPart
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

    class Options(llm.Options):
        max_tokens: int = Field(default=16384, gt=0, description="Maximum new tokens")
        temperature: float = Field(default=0, ge=0, allow_inf_nan=False)
        effort: Literal["none", "low", "medium", "high", "xhigh"] = "none"

    def execute(self, prompt, stream, response, conversation):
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
