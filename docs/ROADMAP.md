# Roadmap

What I'm working toward and where help would go furthest. It's a plan, not a
promise. If something here matters to you, say so in
[Discussions](https://github.com/tuff-app/TUFF/discussions); it really does
change what I work on next.

## Known limits

- **Search hasn't been checked on every model.** DeepSeek V4.1 Flash and Bonsai
  2.5 27B support tools, but there is no recorded search run on them. The same
  goes for GPT-OSS 120B, MiniMax M2.7 and Bonsai 2 27B, and Flint 40B has only
  had one question. Those four are Legacy, so I don't plan to check them.

## Next

- **Benchmarks from more Macs.** I test every release on one 16 GB M2. The
  [leaderboard](https://tuff-app.github.io/benchmarks/) also has results from
  M2, M2 Pro, M4 and M5 Macs with 8 to 32 GB. There is nothing yet from an M1,
  an M3, a Max or Ultra chip, or a Mac with more than 32 GB, and only one from
  an 8 GB Mac.
- **Tested setups for more agents and editors.** There are
  [guides](CODING_AGENTS.md) for opencode, Crush, Pi, aider, Qwen Code and
  [OMP](OMP.md). Claude Code and Codex don't work yet: they send options that
  TUFF's Messages and Responses endpoints refuse.

## Maybe later

- **New models.** New MoE releases are a natural fit. Each one is a big job,
  but it splits into pieces.

## Where help counts most

1. **Run the benchmark** on your Mac and share it. Five minutes, no code.
2. **Report what breaks**, or fix something from the
   [open issues](https://github.com/tuff-app/TUFF/issues). A clear bug report is
   worth as much as a fix.
3. **Try search** on one of the models listed under Known limits, if your Mac
   can run it, and say how it went.
4. **Polish the app.** Accessibility and small UI fixes are easy to review.
5. **Help with a model or faster prompts** if you like engine work.
   Open an issue first so we can plan it.
