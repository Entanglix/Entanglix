# Agent sessions

Your agent works through Entanglix's research tools. They come from an MCP server, a small program that the agent's runtime (Claude Code, Codex, Cursor or another) starts by itself. One command connects a project to it.

## Set up a project

```sh
entanglix setup-project DIR --runtime claude,codex
```

`DIR` is a new or existing folder. Keep it outside the installation and outside a source checkout.

| Option | Meaning |
|---|---|
| `--runtime` | One or more of `claude`, `codex`, `cursor` and `other` |
| `--device` | The GPU for jobs. `auto`, the default, uses the GPU if the GPU component is installed. If there are several, setup lists them, and you name one by its UUID. `cpu` uses none |
| `--agent-command-privilege` | `none`, the default, makes the runtime refuse [your three commands](#your-three-commands). `on-request` makes it ask you each time |
| `--refresh` | Move an existing project to the newest installed version, with its settings |

**What the project then holds:**

- `CLAUDE.md` or `AGENTS.md`: the [conduct](../research-agent.md), which tells the agent how to work and what it leaves to you;
- the runtime's settings;
- links to the installation: `reference/operations` with these pages, `reference/examples`, and `.agents/skills`;
- `research_runs/` for the results, and `.entanglix/project.toml`, which records the version and what setup wrote.

The linked folders are shared by all projects of the installation. Copy an example into the project before you change it.

Setup changes nothing if one of your own files is in the way. It then names the file and prints the settings to add yourself. A refresh also refuses if you edited a file that setup wrote.

Then start a fresh session in the folder. A session that was already open has not read the new files.

In a project, the plain `entanglix` command runs the version that the project was set up with.

## Your three commands

Three commands record decisions that are yours:

| Command | Decides |
|---|---|
| `entanglix investigation-decision` | Starting or resuming an [investigation](investigations.md), approving changed terms, releasing a review |
| `entanglix apply-device-update` | Writing a [calibration](calibration.md#device-update-proposals) into a system file |
| `entanglix promote` | Publishing a design in the [catalog](catalog.md#promotion) |

The research tools do not include them. The agent gives you the exact command, and you run it in your terminal, from the project folder. With `--agent-command-privilege on-request`, the agent may run it after you asked for it, and the runtime shows you the command to approve. Approve each one by itself, never all later ones at once. An unattended session cannot ask, so keep `none` there.

Approving a tool call in the runtime does not decide any of these.

**What protects this rule.** The runtime's settings refuse the plain commands, and the conduct tells the agent not to look for another way. This is cooperation, not a security barrier: an agent with a shell could get around it. Refusal was tested for Codex in unattended sessions. For the other runtimes, rely on the conduct.

## Runtimes

| | Claude Code | Codex | Cursor |
|---|---|---|---|
| Settings that setup writes | `.mcp.json`, `.claude/settings.json` | `.codex/config.toml`, `.codex/rules/operator.rules` | `.cursor/mcp.json`, `.cursor/hooks.json` |
| Entanglix tools run without asking | Yes | Yes | Your own Cursor settings decide |
| GPU hidden from the session's own commands | Yes | Yes | No, set `CUDA_VISIBLE_DEVICES=""` yourself |

In every runtime, trust the project folder when asked, or its settings are not loaded. Your own settings in the runtime can override the project's.

That the tools run without asking does not mean that jobs start without you: by its conduct, the agent launches only what you asked for or agreed to.

### Claude Code

Choose "Use this MCP server" when Claude Code asks about Entanglix. An unattended session ignores what the project's settings allow until you have opened the project once and trusted it. So name every tool that it may use:

```sh
cd DIR
CUDA_VISIBLE_DEVICES="" claude -p '<task>' \
  --output-format stream-json --verbose \
  --mcp-config .mcp.json --strict-mcp-config --setting-sources project \
  --tools Read,Glob,Grep,Write --permission-mode dontAsk \
  --allowedTools Read Glob Grep Write \
    mcp__entanglix__list_capabilities mcp__entanglix__list_investigations \
    mcp__entanglix__list_runs mcp__entanglix__read_run \
    mcp__entanglix__validate_system mcp__entanglix__simulate mcp__entanglix__check
```

This form has no shell, so it cannot run your three commands at all.

### Codex

An unattended session:

```sh
cd DIR
CUDA_VISIBLE_DEVICES="" codex exec --json --skip-git-repo-check \
  -C "$PWD" -s workspace-write \
  -c "projects={\"$PWD\"={trust_level=\"trusted\"}}" \
  -c 'shell_environment_policy.inherit="all"' \
  '<task>'
```

### Cursor

Open the project as Cursor's folder and start a new agent chat. Enable the server if Cursor shows it as disabled. A hook refuses your three commands. This template has not been tested in a live session.

### Other runtimes

`--runtime other` writes `AGENTS.md` and the links, and prints the server entry and the commands to block. Then, in your runtime:

- add the server entry, and set its time limit for one tool call above 3,600 seconds;
- give the agent `AGENTS.md` as its first instructions, under the name that the runtime reads;
- start the session with `CUDA_VISIBLE_DEVICES=""`.

## The tools

| Tool | Does |
|---|---|
| `validate_system` | Checks a system file and shows its operators, dimensions and converted values |
| `list_capabilities` | Shows the installed engines and solvers, your default engines and the devices |
| `simulate`, `sweep`, `control`, `calibrate` | Launch the job that an input file describes |
| `run_script` | Launches [your own script](runs.md#your-own-script) |
| `check` | Runs named checks of a run. For a calibration also `holdout`, `solution` and `expect_coverage` |
| `rerun` | Computes a run's inputs again |
| `list_runs`, `read_run` | Show runs and unfinished launches, or one of them |
| `abort_run`, `reconcile_run` | Stop a run, or [settle an interrupted one](runs.md#recover-an-interrupted-run) |
| `create_investigation`, `revise_investigation`, `record_finding`, `stop_investigation` | Draft or change terms, add a finding, stop |
| `list_investigations`, `read_investigation` | Show all investigations, or [one](#reading-an-investigation) |
| `propose_device_update` | Writes a proposal beside a calibration. You apply it |
| `register_result`, `list_catalog`, `read_entry` | Stage a design, and read the [catalog](catalog.md) |

- **Launches** return as soon as the job is admitted, with its `path` and `run_id`. In an investigation they take `investigation_id` and `base`. `simulate` and `control` also take `values` for what varies.
- **`parent_run_ids`** links a new run to earlier ones, for example a control solve to the sweep that chose its device.
- **Paths** of runs and investigations are relative to `research_runs/`. Input files can be anywhere.
- **`read_run`** returns a summary and names what it left out under `detail_omitted`. `detail=True` returns everything.
- **Dry runs** exist only in a terminal, with `--dry-run`.

### Reading an investigation

`read_investigation` shows the terms, usage, checkpoint, open reviews, the latest finding, and an `attention` list with every run that is active, unknown or not yet reconciled. For more:

- `view="attempts"`: one row for each run, with what varied, metrics and check outcomes;
- `view="events"`: decisions and findings in order;
- `event_id="00000001"`: one event in full.

The two tables, and `list_runs`, come in pages of up to 50 rows, oldest first. If `next_after` is not empty, pass it as `after` for the next page. For a report to read yourself, use [`report-investigation`](investigations.md#findings).

## Long jobs

`read_run(run, wait_seconds=...)` waits for a job to end. One wait can last up to an hour in a project from setup. Each wait that returns costs a request to the model, so long waits are cheaper than frequent ones. Stopping a wait, or closing the session, does not stop the job.

For a job of several hours, the agent ends its turn with the run's path. You can wait in a terminal without using the model, and continue the session afterwards:

```sh
entanglix read-run research_runs/<run> --wait 7200
claude --resume <session-id>          # or: codex exec resume <session-id> 'The run has finished; continue.'
```

A wait that runs out returns while the job is still `active`, so check the state first. A new session works as well: it reads the same records.

If the reply to a launch is lost, see [Waiting and lost replies](runs.md#waiting-and-lost-replies).

## Server settings

Setup fills these in. Change the GPU with `entanglix setup-project DIR --refresh --device UUID`. The others are changed in the runtime's entry for the server, under `args`. After such an edit, the next refresh stops until you restore or move that file, so keep a note of your changes:

| Setting | Meaning |
|---|---|
| `--runs-root` | The folder for all runs. Your own commands must use the same one |
| `--device` | The GPU for jobs, as UUID or number. Empty for none, and [on a Slurm cluster](runs.md#jobs-on-a-slurm-cluster), which assigns GPUs itself |
| `--max-wait` | The longest wait of one `read_run`, in seconds. The runtime's time limit for a tool call must be longer |
| `--state-directory` | Where GPU locks are kept, if your shell sets `XDG_STATE_HOME`. It must be the same for all sessions and terminals |
| `--runner-extras` | For source checkouts only |

Default engines come from the environment variable `ENTANGLIX_ENGINES`, such as `cpu=my-engine`. Set it in the same entry, under `env`. See [Dynamics engines](protocols.md#dynamics-engines).

## Records of a session

`research_runs/_audit/` keeps a file for each connection and two for each tool call:

- **`sessions/`**: the client's name as it reported it, the server's settings, and the versions of the conduct and skills that were offered. Whether the model read a skill is not known.
- **`calls/`**: the request, written before the tool runs, and the outcome. A missing outcome does not mean that no job started. Look in `list_runs`.

These files are for tracing what happened. They do not prove who acted.

## Evaluating an agent

The examples contain their results, so hide them from an agent that you want to test on the same problem. Remove the link `reference/examples`, and in Claude Code also the folder under `permissions.additionalDirectories` in `.claude/settings.json`. Give each test its own project, with only the task and copies of its input files. An agent with a shell could still find the installation.
