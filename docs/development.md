# Development instructions

For maintainers and coding agents working on Entanglix. Root `AGENTS.md` and `CLAUDE.md` point here; research-agent guidance lives separately.

## Document ownership

- [roadmap.md](roadmap.md) owns scope, dependencies, quality criteria, and open choices; [checklist.md](checklist.md) owns completion status and links to acceptance evidence.
- [HARNESS_CONTRACT.md](../HARNESS_CONTRACT.md) owns shared interfaces and execution guarantees; [ADRs](adr/) retain decisions and rationale. Draft recommendations remain proposals.
- [README.md](../README.md) owns supported usage and release notes; [research-agent.md](research-agent.md) owns operational research conduct, supplied separately from development instructions. The [documentation index](README.md) lists the operational docs and ADRs.

## Documentation boundary

| Class | Examples | Lifecycle |
|---|---|---|
| Planning/development | Roadmap, checklist, phase guides, development instructions | Internal implementation guidance; plans are removable after building; omitted from releases |
| Operational harness | Root README, harness contract, research-agent conduct, skills | Retained and maintained for production users and agents |
| Decision records | ADRs | Retained public decisions, rewritten in place when a decision changes, with earlier text in git; consulted when relevant, not automatically loaded into runtime context |

- Operational docs and ADRs stand alone: they never link to or depend on planning/development docs. Planning docs may link to anything.
- Before a planning doc is removed, move lasting decisions into an ADR and operating guidance into an operational doc.
- Repository auto-load files are development entry points. Research sessions use a separate workspace with a copy of the shipped conduct in initial context, the same conduct as MCP instructions, and plain-text skills. Nothing is generated. Avoid `AGENTS.md` or `CLAUDE.md` filenames under `docs/`.

### Planning docs

- [roadmap.md](roadmap.md) — Research direction, scope, milestones, dependencies, quality criteria, and open choices.
- [checklist.md](checklist.md) — Completion status and links to acceptance evidence; progress narratives stay in conversation.
- [environment.md](environment.md) — The GPU, driver and package versions tested on the workstation, and the commands that repeat those tests.
- [m1-guide.md](m1-guide.md) — Completed implementation guide for M1 (Blocks 1–2): model representation, engine integration, scientific fixtures, and acceptance evidence.
- [m2-guide.md](m2-guide.md) — Implementation guide for M2 (Blocks 3–5): run records, verification, drives and frames, and the first simulation and sweep.
- [m3-guide.md](m3-guide.md) — Implementation guide for M3 (Blocks 6a–6b): the first investigation and its evaluation, investigation records, admission, checkpoints and reviews, and agent integration.
- [m4-guide.md](m4-guide.md) — Completed implementation guide for M4 (Block 7): the control spec and generated ProblemSpec, the open baseline, the Piccolo adapter, control checks, and the first gate.
- [m5-guide.md](m5-guide.md) — Implementation guide for M5 (Block 8): control parameters and seed variation, named transitions and Rabi-rate bounds, lineage through MCP, the uncertainty diagnostic, comparison guidance, and the co-design example.
- [s1-guide.md](s1-guide.md) — Implementation guide for S1 (Block 9): jobs submitted to Slurm from a login node, their state and ending, GPU checks, and the cluster evidence.
- [s2-guide.md](s2-guide.md) — Implementation guide for S2 (Block 10): the measurement format, flux parameters and axis binding, extraction, the calibrate protocol, the calibration checks, device-update proposals, investigations and tools, and the calibration example.
- [s3-guide.md](s3-guide.md) — Implementation guide for S3 (Block 11): catalog records and staging, promotion with its check scope, device reuse in jobs and investigation bases, control starting pulses, tools, and the catalog example.
- [0.2.0-gpu-guide.md](0.2.0-gpu-guide.md) — Implementation guide for the 0.2.0 GPU upgrade: the CUDA 13 and JAX stack, cuDensityMat operators and calls, kets and spectra on CUDA, and batched GPU sweeps.
- Phase guides may be added as needed, including before code exists.

## Checks

Run `uv sync --locked --exact`, `uv run --locked --exact pytest`, `uv run --locked --exact ruff check .`, `uv run --locked --exact ruff format --check .`, and `git diff --check` as appropriate to the change. Add an optional extra only for checks that need it. Checks run locally; the repository has no CI.

- Tests that launch jobs build runner environments under the temporary directory; where `/tmp` is a quota-limited tmpfs, set `TMPDIR` to a disk-backed directory such as `/var/tmp`.
- Run GPU tests in their own exact test environment (`UV_PROJECT_ENVIRONMENT`) with both GPU extras, `XLA_PYTHON_CLIENT_PREALLOCATE=false`, and `-m gpu --require-gpu`; dynamiqs on CUDA also needs `JAX_PLATFORMS=cuda,cpu`. Keep the checkout's runner extras unchanged. MCP tests need the `mcp` extra; Julia tests are opt-in through `ENTANGLIX_TEST_JULIA=1` after the Piccolo project is instantiated.
- Retained evidence under `tests/probes/` is refreshed only where a change reaches it: rerun once the acceptance studies and probes whose plans reach the changed code, and replace only their summaries and reports. A summary may keep an earlier policy version when no later change affects it. Keep the tree and runner profile fixed until the studies finish, write reports outside the checkout, and copy them into `tests/probes/` afterwards, so recorded provenance describes the tree that produced them. A live agent session runs only on the owner's word.

## A research project from a checkout

`entanglix setup-project` needs an installation. To run agent sessions on the code of a checkout, connect a project by hand. Give the server an environment of its own, so that an exact sync for another command cannot remove its packages while it runs:

```sh
export ENTANGLIX_CHECKOUT="$HOME/Projects/Entanglix"
export PROJECT="$HOME/Projects/my-research"
(cd "$ENTANGLIX_CHECKOUT" && UV_PROJECT_ENVIRONMENT="$PWD/.venv-mcp" uv sync --locked --exact --extra mcp)
export PATH="$ENTANGLIX_CHECKOUT/.venv-mcp/bin:$PATH"

mkdir -p "$PROJECT/.agents" "$PROJECT/reference"
cp "$ENTANGLIX_CHECKOUT/docs/research-agent.md" "$PROJECT/AGENTS.md"      # CLAUDE.md for Claude Code
ln -s "$ENTANGLIX_CHECKOUT/skills" "$PROJECT/.agents/skills"
ln -s "$ENTANGLIX_CHECKOUT/docs/operations" "$PROJECT/reference/operations"
ln -s "$ENTANGLIX_CHECKOUT/examples" "$PROJECT/reference/examples"
```

The links follow the checkout. Copy the conduct again when it changes. Never copy the repository's own `AGENTS.md` or `CLAUDE.md`, planning documents or test answers into a research project.

**Server entry.** Use absolute paths; neither format expands variables. All jobs of a checkout share one `.venv-runner`, so every session and terminal must name the same runner extras, also for CPU jobs. For Codex, in `.codex/config.toml`:

```toml
[mcp_servers.entanglix]
command = "<checkout>/.venv-mcp/bin/python"
args = ["-m", "entanglix.mcp", "--runs-root", "<project>/research_runs", "--device", "<GPU UUID, or empty>", "--runner-extras", "cuquantum", "differentiable-cuda", "--max-wait", "3600"]
startup_timeout_sec = 60
tool_timeout_sec = 3660
default_tools_approval_mode = "approve"
```

For Claude Code, `.mcp.json` takes the same `command` and `args` under `mcpServers.entanglix`, with `"timeout": 3660000`. That value is in milliseconds, and it also keeps Claude Code from ending a call after 30 silent minutes.

**The three commands that belong to the user.** For Codex, in `.codex/rules/operator.rules`:

```python
prefix_rule(
    pattern=["entanglix", ["investigation-decision", "apply-device-update", "promote"]],
    decision="forbidden",
    justification="Human action: the operator runs this in their own terminal.",
)
```

For Claude Code, `.claude/settings.json` lists `Bash(entanglix investigation-decision:*)` and the other two under `permissions.deny`, `mcp__entanglix__*` under `permissions.allow`, and the three linked folders under `permissions.additionalDirectories`. For Cursor, take both files from a project that `setup-project` made.

**What was tested.** Unattended Codex sessions with this rule refused the three plain commands. In four unattended Claude Code sessions without a shell, the conduct was there before the first reply. No retained session tests the Claude Code permissions, the `on-request` setting or Cursor. Claim that a runtime refuses these commands only after a live test of that form.

## Working rules

- Never name a private solver or private project in repository text, and never import a private solver directly; private plugins attach through entry points ([roadmap Appendix A](roadmap.md#appendix-a--private-solver-and-engine-plugins)).
- Keep contributor instructions out of research-agent guidance; research sessions receive their conduct and skills through a separate workspace and the MCP server.
- Keep core imports and CPU tests usable without GPU or private packages. Preserve [ADR-0001's numerical policy](adr/0001-mandate.md#33-units-time-grid-and-truncation-defaults).
- Lean by default: reuse existing facilities and implement capabilities when needed.
- Markdown keeps each paragraph and list item on one line; editors wrap it to the window. Code blocks and tables keep their own lines.
- ADRs hold design decisions only, stated as final. Document organization belongs in the docs index, and edit history in git. A substantive change to an accepted decision rewrites that ADR in place with a revised date; earlier text stays in git.
- Link acceptance artifacts from the checklist; distinguish implemented, validated, and planned behavior. Keep progress narratives in conversation. Retain implementation details and scientific evidence in the appropriate operational docs, code, tests, or artifacts.
- Commit or push only with the user's go-ahead. A request to "save" means stash.

## Branches and releases

- All branches and release tags live in the public repository.
- `development` holds the full history and every document. Work and pull requests go here.
- `main` holds the release history without the development history; each release adds one commit. It omits `docs/roadmap.md`, `docs/checklist.md`, `docs/development.md`, `docs/environment.md`, `docs/*-guide.md`, `tests/probes`, and the test that reads a probe, and its own `AGENTS.md` and `CLAUDE.md` point to setup and the research workspace.
- `checkpoint` holds each release's source without the development history: one commit per release, whose tree is that release's `development` commit before the omissions and `AGENTS.md` changes for `main`.
- Never merge `development` into `main`. Before a release, `pyproject.toml` and the README release notes name the version, `pyproject.toml` names a PyPI release or a fixed commit of scqubits and qutip-cuquantum, never a branch, and the worktree is clean. Release `X.Y.Z` from `development` commit `C`:

  ```
  git switch main                           # first release: git switch --orphan main
  git rm -rq --ignore-unmatch . && git checkout C -- .
  git rm -rfq --ignore-unmatch docs/roadmap.md docs/checklist.md docs/development.md docs/environment.md 'docs/*-guide.md' tests/probes tests/test_agent_evaluation.py
  git checkout HEAD -- AGENTS.md CLAUDE.md  # first release: write them instead
  git add AGENTS.md CLAUDE.md
  git commit -m "Entanglix X.Y.Z (development C)"
  git tag -a vX.Y.Z -m "Entanglix X.Y.Z"
  git branch -f checkpoint "$(git commit-tree 'C^{tree}' -p checkpoint -m 'Entanglix X.Y.Z release checkpoint (development C)')"  # first release: omit -p checkpoint
  ```

- The owner reviews and pushes `main`, `checkpoint`, and the tag.

## Reviews

- Review the requested target against its purpose. Report only changes it should carry, marked blocking or not. List anything outside it separately and briefly, labeled when an earlier review missed it; do not apply or record it.
- Follow-up reviews check the applied changes and their effects, not the whole target, unless asked.
- Planning docs hold what the next step needs to start. Details settled during implementation belong in code, tests, and operational docs.
