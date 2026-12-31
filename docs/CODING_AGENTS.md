# Coding agents with TUFF

These setups were run against TUFF's local server on a real task: run a small
project's tests, fix the bug they show, and run them again, then add a function
and its test in a second message. All of them were tested on a 16 GB M2 with
Gemma 4 26B-A4B and TUFF 15.3.0. [OMP](OMP.md) has its own page.

| Agent | Tested version | Context it needs |
| --- | --- | --- |
| [opencode](#opencode) | 1.19.6 | 16K |
| [Crush](#crush) | 1.2.1 | 16K |
| [Pi](#pi) | 1.12.0 | 16K |
| [aider](#aider) | 0.86.2 | 16K |
| [Qwen Code](#qwen-code) | 0.35.1 | 32K |

## Before you start

1. Turn on **Background API** in TUFF. It listens on `http://127.0.0.1:8080`.
2. Pick a model ID from `curl http://127.0.0.1:8080/v1/models`. The list also
   says how much context each model gets on your Mac. The examples below use
   `gemma-4-26b-a4b-it`.
3. For more context, turn off **Auto** for the model in **Settings > Models**
   and choose a bigger **Context**.

The API key can be any text; TUFF ignores it on your own Mac. The agent runs
the commands and edits the files. TUFF only returns the model's tool calls, so
the agent's own approval settings are what protect your project.

The first answer is slow because the model has to read the agent's
instructions, which are up to about 10,000 tokens. On the 16 GB M2, with other
apps open, that took one to seven minutes. TUFF keeps what it has read, so most
later steps took 5 to 80 seconds. The whole first task took between 1 and 11
minutes.

Gemma 4 26B-A4B got the task right in every agent here, but it does make small
mistakes. While adding the test it once wrote `__mainname__` for `__main__`,
it once left the same test in twice, and in aider it once made a stray file
named after a sentence. Read the changes before you keep them.

Cline 3.0.77 connects, but I couldn't get it to finish. It hands files to the
model with every quote escaped, and Gemma copied the escapes into its edits, so
none of them matched. Claude Code and Codex are refused on their first request,
because they send options TUFF's Messages and Responses endpoints don't
support.

## opencode

Add TUFF to `opencode.json` in your project, or to
`~/.config/opencode/opencode.json` for every project:

```json
{
  "$schema": "https://opencode.ai/config.json",
  "model": "tuff/gemma-4-26b-a4b-it",
  "small_model": "tuff/gemma-4-26b-a4b-it",
  "provider": {
    "tuff": {
      "npm": "@ai-sdk/openai-compatible",
      "name": "TUFF",
      "options": { "baseURL": "http://127.0.0.1:8080/v1" },
      "models": {
        "gemma-4-26b-a4b-it": {
          "name": "Gemma 4 26B-A4B",
          "limit": { "context": 16384, "output": 4096 }
        }
      }
    }
  }
}
```

Then run `opencode`. Setting `small_model` to the same model keeps chat titles
on your Mac and stops TUFF from switching models for them.

This needs TUFF 15.3.0 or newer. Older versions refuse opencode's title
request.

## Crush

Put this in `~/.config/crush/crush.json`:

```json
{
  "$schema": "https://charm.land/crush.json",
  "providers": {
    "tuff": {
      "name": "TUFF",
      "type": "completions",
      "base_url": "http://127.0.0.1:8080/v1",
      "api_key": "tuff",
      "discover_models": false,
      "models": [
        {
          "id": "gemma-4-26b-a4b-it",
          "name": "Gemma 4 26B-A4B",
          "context_window": 16384,
          "default_max_tokens": 4096
        }
      ]
    }
  },
  "models": {
    "large": { "provider": "tuff", "model": "gemma-4-26b-a4b-it" },
    "small": { "provider": "tuff", "model": "gemma-4-26b-a4b-it" }
  }
}
```

Then run `crush`. Crush can find TUFF's models by itself, but it doesn't pick
up their context size that way, so list the ones you use.

## Pi

Put this in `~/.pi/agent/models.json`:

```json
{
  "providers": {
    "tuff": {
      "baseUrl": "http://127.0.0.1:8080/v1",
      "api": "openai-completions",
      "apiKey": "tuff",
      "models": [
        { "id": "gemma-4-26b-a4b-it", "contextWindow": 16384, "maxTokens": 4096 }
      ]
    }
  }
}
```

Then start it with the model:

```sh
pi --provider tuff --model gemma-4-26b-a4b-it
```

Pi has the shortest instructions of the agents here that use tools, so it
starts fastest.

## aider

```sh
aider --openai-api-base http://127.0.0.1:8080/v1 --openai-api-key tuff \
  --model openai/gemma-4-26b-a4b-it --no-show-model-warnings
```

Add `--auto-test --test-cmd "python3 -m unittest"` (or your own test command)
and aider runs your tests after each edit. aider doesn't use tool calls: you
choose the files with `/add`, and it commits each change to git unless you pass
`--no-auto-commits`.

## Qwen Code

Qwen Code's instructions alone are about 9,700 tokens. With a 16K context it
leaves itself no room to answer and stops with "Response truncated due to token
limits", so give the model a 32K context in TUFF first.

Put this in `~/.qwen/settings.json`:

```json
{
  "modelProviders": {
    "openai": [
      {
        "id": "gemma-4-26b-a4b-it",
        "name": "Gemma 4 26B-A4B (TUFF)",
        "baseUrl": "http://127.0.0.1:8080/v1",
        "envKey": "TUFF_API_KEY",
        "generationConfig": {
          "timeout": 1800000,
          "contextWindowSize": 32768,
          "samplingParams": { "max_tokens": 4096 }
        }
      }
    ]
  },
  "env": { "TUFF_API_KEY": "tuff" },
  "security": { "auth": { "selectedType": "openai" } },
  "model": { "name": "gemma-4-26b-a4b-it" }
}
```

Then start it with a longer wait, because it gives up after four minutes
without a reply:

```sh
QWEN_STREAM_IDLE_TIMEOUT_MS=1800000 qwen
```

Starting again with `qwen -c` reads everything from the beginning, so it's
slower than carrying on in the same window. My second task hadn't finished
after 15 minutes that way, though its tests passed by then.

Qwen Code's background memory feature asks for a forced tool call, which TUFF
refuses with `tool_choice=required is not supported`. Everything else carries
on.
