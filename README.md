# llm-fermion

Run Neutrino-2 locally from [Simon Willison’s LLM](https://llm.datasette.io/) CLI.
Each prompt starts a fresh `fermion generate` process that exits after the
response. The plugin sets `FERMION_CHAT_LOCAL=1` for that process so Fermion
skips any running API server.

## Installation

You’ll need Python 3.10 or later, LLM 0.38 or later, and the Fermion CLI
with Neutrino-2 weights downloaded. Both `llm` and `fermion` must be on your
`PATH`. Check that the model works on its own first.

```sh
fermion generate neutrino-2 'Reply with only the word OK.'
```

Install directly from GitHub with Git on your PATH.

```sh
llm install git+https://github.com/jhorology/llm-fermion.git
```

If you already have a local copy, run `llm install .` from the repository root.

## Quick start

```sh
llm -m fermion 'Explain shell pipes in one sentence.'
```

Use `-m fermion` or `-m neutrino-2` to select the local model. Omitting `-m`
uses your LLM default, which may send prompts to a remote provider.

### Pipe in text

```sh
# Extract a detail using a system instruction
printf 'Meet at Shibuya Station tomorrow at 10 am.\n' | llm -m fermion -s 'Return only the meeting location.'

# Summarize a file
cat README.md | llm -m fermion 'Summarize this in three bullet points.'

# Draft a commit message without saving the interaction to LLM history
git diff --staged | llm -m fermion -n 'Write a one-line commit message for these changes.'
```

### Continue a conversation

```sh
llm -m fermion 'Remember the code word cherry. Reply with OK.'
llm -m fermion -c 'What was the code word?'
```

The `-c` flag continues the most recently saved conversation. For an
interactive session, run `llm chat -m fermion`. Each turn starts a new process
and sends the history again, so longer conversations take more time to process.

### Use tools

```sh
llm -m fermion -o effort low -T llm_time --td 'What time is it?'
```

Use `-o effort low` or higher with tools. At the default `none`, Neutrino-2
sometimes announces a tool call and then stops without making it.

Tools use Neutrino-2's own tool-call format. `fermion generate` cannot declare
tools, so these prompts run `fermion_bridge.py` with the Python interpreter
behind your `fermion` command. The bridge imports Fermion internals (written
against fermion-research 0.3.46) and may need changes after a Fermion update.
Prompts without tools still use `fermion generate`. Each step of a tool loop
loads the model again. If the interpreter is not found, set `FERMION_PYTHON`.

### Adjust generation

```sh
llm -m fermion -o max_tokens 128 -o temperature 0.3 'Write a haiku about snow.'
llm -m fermion -o effort low --no-stream 'How can I multiply 17 by 23 mentally?'
```

| Option | Default | Description |
| --- | --- | --- |
| `max_tokens` | `16384` | Maximum new tokens, limited by the remaining context window |
| `temperature` | `0` | Sampling temperature. Use zero for greedy decoding |
| `effort` | `none` | Reasoning effort. Choose `none`, `low`, `medium`, `high`, or `xhigh` |

Responses stream by default. Use `--no-stream` to print the complete answer at once.

## Privacy and limitations

- LLM normally saves prompts and responses locally. Use `-n` to skip logging for one request.
- Fermion receives the prompt as a command-line argument. It may appear in process listings even with `-n`. Split large inputs if they exceed your operating system’s argument size limit.
- The plugin supports text and tools, not attachments. In prompts without tools, since `fermion generate` takes a single prompt, the plugin combines system instructions (`-s`), conversation history, and the current request into one string. The model may treat system instructions as ordinary user text.

## Development

Run these commands from the repository root. The editable install points to
this directory, so repeat it if you move the checkout.

```sh
llm install -e .
llm models -m fermion --options
uv run --no-project --with-editable . python -m unittest -v
```

The unit tests use a stand-in CLI and do not load model weights.

### Benchmark

Run `python3 benchmark.py` with the plugin installed and Neutrino-2 available
locally. The script warms up each command once, then alternates between them
for five runs each. It asks for a one-word reply (`OK`) and reports median
times from process launch to the first output byte and to process exit.

On an Apple M4 Max with LLM 0.38 and fermion-research 0.3.46, we measured the following times.

| Command | First output | Total |
| --- | ---: | ---: |
| `fermion generate neutrino-2` | 0.965 s | 1.060 s |
| `llm -m fermion` | 1.087 s | 1.203 s |

#### Cold start

The first run after a reboot also has to read the 4.84 GB weights file from
disk. On the same machine, with none of the weights in the page cache, we
measured one cold run and then the median of five warm runs.

| `fermion generate neutrino-2` | First output | Total |
| --- | ---: | ---: |
| First run after reboot | 2.644 s | 2.736 s |
| Warm, same session | 0.940 s | 1.029 s |

The cold figures come from a single run, since the weights stay cached
afterwards. `benchmark.py` does not measure this case because it warms up first.
We did not measure a cold `llm -m fermion` run.

## License

[MIT](LICENSE)
