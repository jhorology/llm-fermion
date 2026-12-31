"""Compare fresh CLI processes with cached weights, including startup time."""

import os
from statistics import median
import subprocess
from time import perf_counter


def measure(command):
    start = perf_counter()
    with subprocess.Popen(
        command,
        bufsize=0,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=dict(os.environ, FERMION_CHAT_LOCAL="1"),
    ) as process:
        first = process.stdout.read(1)
        latency = perf_counter() - start
        rest, errors = process.communicate()
        elapsed = perf_counter() - start
        if process.returncode or not first:
            raise RuntimeError(errors.decode())
        return latency, elapsed, (first + rest).decode().strip()


if __name__ == "__main__":
    prompt = "Reply with only the word OK."
    commands = {
        "direct": ["fermion", "generate", "--max-new", "32", "neutrino-2", prompt],
        "plugin": ["llm", "-n", "-m", "fermion", "-o", "max_tokens", "32", prompt],
    }
    for command in commands.values():
        measure(command)
    results = {name: [] for name in commands}
    for _ in range(5):
        for name, command in commands.items():
            first, total, answer = measure(command)
            print(name, f"{first:.3f}s first, {total:.3f}s total", repr(answer))
            if answer != "OK":
                raise RuntimeError("Unexpected response")
            results[name].append((first, total))
    for name, rows in results.items():
        first, total = map(median, zip(*rows))
        print(name, f"median: {first:.3f}s first, {total:.3f}s total")
