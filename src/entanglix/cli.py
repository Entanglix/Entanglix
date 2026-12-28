"""System validation, authored CPU jobs, and retained attempt inspection."""

import argparse
import json
import signal
import sys
from importlib import import_module
from pathlib import Path

from entanglix import __version__


class Parser(argparse.ArgumentParser):
    def error(self, message: str) -> None:
        self.print_usage(sys.stderr)
        self.exit(64, f"{self.prog}: error: {message}\n")


def _operator_meaning(name: str, provenance: dict[str, object]) -> str:
    if "asset_sha256" in provenance:
        return "declared by the spec"
    if "subsystems" in provenance:
        subsystem, _, local = name.partition(".")
        return _operator_meaning(local, provenance["subsystems"][subsystem])
    if name == "charge" or (name.startswith("node") and name.endswith(".charge")):
        return "n − ng in Cooper-pair units"
    if name.startswith("node") and name.endswith(".phase"):
        return "node phase in radians"
    return {
        "phase": "extended-coordinate phase in radians",
        "cos_phase": "cosine of phase",
        "sin_phase": "sine of phase",
        "annihilation": "oscillator lowering operator a",
        "number": "oscillator occupation a†a",
        "position": "oscillator quadrature a + a†",
    }.get(name, "declared by the spec")


def _print_circuit_diagnostics(provenance: dict[str, object], label: str) -> None:
    if "transformation" in provenance:
        print(
            f"{label} transformation ({provenance['transformation_source']}): {provenance['transformation']}"
        )
        if "hierarchy" in provenance:
            print(
                f"{label} hierarchy: {provenance['hierarchy']}, keeping "
                f"{provenance['hierarchy_levels']} eigenstates of subsystems "
                f"{', '.join(provenance['subsystem_bases'])}"
            )
        print(f"{label} node offset charges: {provenance['node_offsets']}")
        print(f"{label} derived coordinate offset charges: {provenance['coordinate_offsets']}")
        if provenance["dropped_offsets"]:
            print(f"{label} dropped extended-coordinate offsets: {provenance['dropped_offsets']}")
        for loop in provenance["oriented_loops"]:
            first, second = loop["nodes"]
            bound = f" from parameter {loop['parameter']}" if "parameter" in loop else ""
            print(
                f"{label} closure branch {loop['branch']} ({first}→{second}): "
                f"{loop['value']} {loop['unit']}{bound}"
            )
    for name, child in provenance.get("subsystems", {}).items():
        _print_circuit_diagnostics(child, name)


def _varied_values(items: list[str]) -> dict[str, int | float] | None:
    values = {}
    for item in items:
        target, separator, value = item.partition("=")
        if not separator or not target or target in values:
            raise ValueError("--vary requires a unique TARGET=VALUE")
        # Integer literals stay exact, so seeds above 2**53 keep their value.
        try:
            values[target] = int(value)
        except ValueError:
            values[target] = float(value)
    return values or None


def _print_installation_result(command: str, action: str | None, result: dict) -> None:
    if command == "components":
        if action == "add":
            label = "GPU engines" if result["component"] == "gpu" else "Piccolo solver"
            print(f"{label} {result['status']}.")
            for check in result.get("gpu_check", []):
                print(f"GPU check on {check.get('device', 'a compute node')}: {check['status']}.")
                if check.get("detail"):
                    print(check["detail"])
        else:
            print(f"Entanglix {result['version']} at {result['path']}")
            print(f"Installed components: {', '.join(result['components'])}")
            for gpu in result["gpus"]:
                print(f"Detected GPU: {gpu['name']} ({gpu['uuid']})")
            for name, instruction in result["can_add"].items():
                print(f"Add {name}: {instruction}")
    elif command == "plugins":
        if action == "remove":
            print(f"Plugin {result['plugin']} {result['status']}.")
            return
        entries = {result["plugin"]: result} if action == "add" else result
        if not entries:
            print("No user-installed engine or solver plugins.")
        else:
            for name, plugin in entries.items():
                registrations = "; ".join(
                    f"{kind}: {', '.join(plugin[kind])}"
                    for kind in ("engines", "solvers")
                    if plugin.get(kind)
                )
                label = f"{name} {plugin['version']}" if "version" in plugin else name
                if action == "add":
                    label += f" {plugin['status']}"
                print(label + (f" ({registrations})" if registrations else ""))
    else:
        print(f"Removed Entanglix {result['removed']}.")
        print(result["note"])


def _components(args):
    from entanglix import installation

    if args.action is None:
        result = installation.status()
    elif args.name is None:
        raise ValueError("name the component to add: gpu or piccolo")
    else:
        result = installation.add_component(args.name)
    return _installation_result(args, result)


def _plugins(args):
    from entanglix import installation

    if args.action is None:
        result = installation.plugins()
    elif args.target is None:
        raise ValueError(
            "name a project directory or wheel to add"
            if args.action == "add"
            else "name the plugin to remove"
        )
    elif args.action == "add":
        result = installation.add_plugin(Path(args.target))
    else:
        result = installation.remove_plugin(args.target)
    return _installation_result(args, result)


def _remove(args):
    from entanglix import installation

    return _installation_result(args, installation.remove_version(args.version))


def _installation_result(args, result):
    if not sys.stdout.isatty():
        return result
    _print_installation_result(args.command, getattr(args, "action", None), result)


def _setup_project(args):
    from entanglix.project_setup import setup_project

    setup = setup_project(
        args.directory,
        runtimes=tuple(filter(None, (args.runtime or "").replace(" ", "").split(","))) or None,
        device=args.device,
        privilege=args.agent_command_privilege,
        refresh=args.refresh,
    )
    print(
        f"Set up {setup['directory']} for {', '.join(setup['runtimes'])} on Entanglix "
        f"{setup['installation_version']} (device {setup['device']})."
    )
    print("\n".join(setup["next"]))


def _of(module: str):
    """One of the package's modules, imported by the command that needs it."""
    return import_module(f"entanglix.{module}")


def _validate(args):
    from entanglix.models import load_system

    system = load_system(args.system)
    print(f"valid system: {system.id} ({system.basis}, dimensions {system.dimensions})")
    print("operators:")
    for name in sorted(system.operators):
        print(f"  {name}: {_operator_meaning(name, system.provenance)}")
    _print_circuit_diagnostics(system.provenance, "circuit")


def _validate_dataset(args):
    from entanglix.measurements import dataset_report, load_dataset

    return dataset_report(load_dataset(args.dataset, raw_file=args.raw_file))


def _report_investigation(args):
    from entanglix.investigation_report import report_investigation

    text = report_investigation(args.investigation)
    if args.output:
        args.output.write_text(text)
    else:
        print(text, end="")


def _reconcile_run(args):
    from entanglix.runner import read_run, record_reconciliation

    record_reconciliation(args.run, last_observed_state=args.state)
    return read_run(args.run)


def _launch(args, function, *positional, **arguments):
    """Supervise a job here, or hand it to a separate session."""
    from entanglix import slurm

    # A supervising command stops its job on termination or hangup, as on Ctrl-C. A job in
    # Slurm does not depend on this connection, so there a hangup ends only the command.
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    if slurm.settings() is None:
        signal.signal(signal.SIGHUP, signal.default_int_handler)
    if not args.detach:
        return function(*positional, **arguments)
    import inspect

    from entanglix.launches import launch_job

    arguments = dict(inspect.signature(function).bind(*positional, **arguments).arguments)
    return launch_job("check" if function.__name__ == "check_run" else function.__name__, arguments)


def _run_script(args):
    from entanglix.runner import run_script

    inputs = {}
    for item in args.input:
        name, separator, path = item.partition("=")
        if not separator or not name or not path or name in inputs:
            raise ValueError("--input requires a unique NAME=PATH")
        inputs[name] = Path(path)
    return _launch(
        args,
        run_script,
        args.system,
        args.script,
        inputs=inputs,
        runs_root=args.runs_root,
        parent_run_ids=tuple(args.parent_run),
        timeout_seconds=args.timeout,
        investigation_id=args.investigation,
        base=args.base,
    )


def _rerun(args):
    from entanglix.runner import rerun

    return _launch(args, rerun, args.run, runs_root=args.runs_root, timeout_seconds=args.timeout)


def _check(args):
    from entanglix.corrector.verification import check_run

    return _launch(
        args,
        check_run,
        args.run,
        tuple(args.names),
        timeout_seconds=args.timeout,
        refinement=args.refinement,
        holdout=args.holdout,
        solution=args.solution,
        expect_coverage=args.expect_coverage,
    )


def _protocol(args):
    protocol = _of(f"protocols.{args.command}")
    varied = {"values": _varied_values(args.vary)} if "vary" in args else {}
    return _launch(
        args,
        getattr(protocol, args.command),
        args.protocol,
        **varied,
        runs_root=args.runs_root,
        parent_run_ids=tuple(args.parent_run),
        dry_run=args.dry_run,
        investigation_id=args.investigation,
        base=args.base,
    )


def main(argv: list[str] | None = None) -> int:
    try:
        return _main(argv)
    except KeyboardInterrupt:
        print("entanglix: interrupted", file=sys.stderr)
        return 130


def _parser() -> Parser:
    from entanglix.corrector import CHECK_DEFINITIONS

    parser = Parser(prog="entanglix", description="Quantum system research harness.")
    parser.add_argument("--version", action="version", version=f"entanglix {__version__}")
    subcommands = parser.add_subparsers(dest="command")

    def shared(*arguments, **options):
        """Options that several commands take."""
        parent = Parser(add_help=False)
        parent.add_argument(*arguments, **options)
        return parent

    root = shared(
        "--runs-root",
        type=Path,
        default=Path("research_runs"),
        help="runs root (default: ./research_runs)",
    )
    solution = shared(
        "--solution", type=int, help="calibration solution index, required among several"
    )
    job = shared(
        "--detach", action="store_true", help="return admission; supervise in a separate session"
    )
    launch = Parser(add_help=False, parents=[root, job])
    launch.add_argument("--parent-run", action="append", default=[], help="parent run ID")
    launch.add_argument("--investigation", help="started investigation ID under the runs root")
    launch.add_argument("--base", help="permitted investigation base name")
    preview = shared(
        "--dry-run", action="store_true", help="validate and preview without creating a run"
    )
    vary = shared(
        "--vary",
        action="append",
        default=[],
        metavar="TARGET=VALUE",
        help="varied value within the investigation scope; repeat as needed",
    )

    def command(name, run, help, *parents):
        added = subcommands.add_parser(name, help=help, parents=parents)
        added.set_defaults(run_command=run)
        return added

    added = command("validate", _validate, "validate a system TOML")
    added.add_argument("system", help="path to system.toml")
    added = command("validate-dataset", _validate_dataset, "validate a measurement dataset")
    added.add_argument("dataset", help="path to the dataset TOML")
    added.add_argument("--raw-file", help="raw laboratory file whose declared digest is checked")
    added = command(
        "split-dataset",
        lambda args: _of("measurements").split_dataset(
            args.dataset, args.lower, args.upper, holdout=args.holdout, remainder=args.remainder
        ),
        "split a dataset by a closed bias range into two new datasets",
    )
    added.add_argument("dataset", help="path to the dataset TOML")
    added.add_argument("--lower", type=float, required=True, help="range start, in bias units")
    added.add_argument("--upper", type=float, required=True, help="range end, in bias units")
    added.add_argument("--holdout", required=True, help="new TOML path for the part inside")
    added.add_argument("--remainder", required=True, help="new TOML path for the rest")

    added = command(
        "run-script", _run_script, "run an authored CPU script with retained records", launch
    )
    added.add_argument("script", type=Path, help="standalone Python script")
    added.add_argument(
        "--system", required=True, type=Path, help="system.toml required for every research script"
    )
    added.add_argument(
        "--input",
        action="append",
        default=[],
        metavar="NAME=PATH",
        help="freeze an additional input under spec/; repeat as needed",
    )
    added.add_argument(
        "--timeout", type=float, help="job time limit in seconds; default: unlimited"
    )
    for name, help, *parents in (
        ("simulate", "run one simulation protocol", vary),
        ("sweep", "run a static or dynamic grid"),
        ("control", "solve a closed-system gate on CPU", vary),
        ("calibrate", "fit device parameters to training spectroscopy on CPU"),
    ):
        added = command(name, _protocol, help, launch, preview, *parents)
        added.add_argument("protocol", type=Path, help=f"path to {name}.toml")
    added = command(
        "rerun",
        _rerun,
        "replay a script or protocol run's frozen inputs under a new linked run ID",
        job,
    )
    added.add_argument("run", type=Path, help="earlier attempt directory")
    added.add_argument(
        "--runs-root", type=Path, help="output root; default: the earlier attempt's root"
    )
    added.add_argument(
        "--timeout", type=float, help="override a script's recorded time limit in seconds"
    )
    added = command("check", _check, "list relevant checks, or run named checks", job, solution)
    added.add_argument("run", type=Path, help="source attempt directory")
    added.add_argument("names", nargs="*", help=", ".join(CHECK_DEFINITIONS))
    added.add_argument("--timeout", type=float, help="check time limit in seconds")
    added.add_argument("--refinement", type=Path, help="replacement [refinement.*] declarations")
    added.add_argument("--holdout", type=Path, help="holdout dataset for a calibration run")
    added.add_argument(
        "--expect-coverage",
        nargs=2,
        type=float,
        metavar=("WITHIN", "MINIMUM"),
        help="expected holdout coverage within 1 or 2 prediction uncertainties",
    )

    attempt = shared("run", type=Path, help="attempt directory")
    command(
        "list-runs",
        lambda args: _of("runner").list_runs(args.runs_root),
        "list all retained attempts",
        root,
    )
    added = command(
        "read-run",
        lambda args: _of("runner").read_run(args.run, wait_seconds=args.wait),
        "read an attempt's records and log tail",
        attempt,
    )
    added.add_argument("--wait", type=float, default=0, help="wait seconds; no command-line cap")
    command(
        "abort-run",
        lambda args: _of("runner").abort_run(args.run),
        "stop an attempt's job process group",
        attempt,
    )
    added = command(
        "reconcile-run", _reconcile_run, "record an interrupted attempt's uncertainty", attempt
    )
    added.add_argument("--state", required=True, help="last observed state or recovery diagnostic")
    command(
        "capabilities",
        lambda args: _of("runner").list_capabilities(),
        "list runner operations and installed engine/device support",
    )

    added = command(
        "propose-device-update",
        lambda args: _of("proposals").propose_device_update(args.run, solution=args.solution),
        "write a device-update proposal from a calibrate run",
        solution,
    )
    added.add_argument("run", type=Path, help="completed calibrate attempt directory")
    added = command(
        "apply-device-update",
        lambda args: _of("proposals").apply_device_update(args.proposal, args.system),
        "operator action: write a proposal into its unchanged system file",
    )
    added.add_argument("proposal", type=Path, help="proposal file in the run's proposals/")
    added.add_argument("system", type=Path, help="authored system.toml to update")
    added = command(
        "register-result",
        lambda args: _of("catalog").register_result(
            args.run,
            args.design,
            claim=args.claim,
            point=args.point,
            solution=args.solution,
            artifact=args.artifact,
        ),
        "stage a device, a pulse, or both from a completed run",
        solution,
    )
    added.add_argument("run", type=Path, help="completed attempt directory")
    added.add_argument("--design", required=True, choices=["device", "pulse", "device_and_pulse"])
    added.add_argument("--claim", required=True, help="what the candidate is offered as")
    added.add_argument("--point", type=int, help="sweep point index")
    added.add_argument("--artifact", help="a system or pulse file the script published")
    added = command(
        "promote",
        lambda args: _of("catalog").promote(args.id, args.runs_root),
        "operator action: promote a staged design with its recorded check scope",
        root,
    )
    added.add_argument("id", help="staged candidate ID")
    command(
        "list-catalog",
        lambda args: _of("catalog").list_catalog(args.runs_root),
        "list staged and promoted designs",
        root,
    )
    added = command(
        "read-entry",
        lambda args: _of("catalog").read_entry(args.id, args.runs_root),
        "read a staged candidate or promoted entry with its source lineage",
        root,
    )
    added.add_argument("id", help="staged candidate or promoted entry ID")

    added = command(
        "create-investigation",
        lambda args: _of("investigations").create_investigation(
            args.spec, runs_root=args.runs_root
        ),
        "record a draft investigation",
        root,
    )
    added.add_argument("spec", type=Path, help="investigation terms TOML")
    command(
        "list-investigations",
        lambda args: _of("investigations").list_investigations(args.runs_root),
        "list retained investigations",
        root,
    )
    investigation = shared("investigation", type=Path, help="investigation directory")
    added = command(
        "revise-investigation",
        lambda args: _of("investigations").revise_investigation(args.investigation, args.spec),
        "propose complete revised terms",
        investigation,
    )
    added.add_argument("spec", type=Path, help="complete replacement terms TOML")
    command(
        "read-investigation",
        lambda args: _of("investigations").read_investigation(args.investigation),
        "read terms and event history",
        investigation,
    )
    added = command(
        "report-investigation",
        _report_investigation,
        "render retained investigation history as Markdown",
        investigation,
    )
    added.add_argument("--output", type=Path, help="write a file instead of standard output")
    added = command(
        "record-finding",
        lambda args: _of("investigations").record_finding(args.investigation, args.finding),
        "append research reasoning and references",
        investigation,
    )
    added.add_argument("finding", type=Path, help="authored finding TOML")
    added = command(
        "investigation-decision",
        lambda args: _of("investigations").record_user_decision(
            args.investigation,
            args.action,
            revision=args.revision,
            review_name=args.review,
            note=args.note,
        ),
        "operator action: start, approve, resume, or release review",
        investigation,
    )
    added.add_argument("action", choices=["start", "approve-revision", "resume", "release-review"])
    added.add_argument("--revision", type=int, help="required for start and approve-revision")
    added.add_argument("--review", help="open review name for release-review")
    added.add_argument("--note", default="")
    added = command(
        "stop-investigation",
        lambda args: _of("investigations").stop_investigation(
            args.investigation, args.reason, note=args.note
        ),
        "close admission and cancel outstanding jobs",
        investigation,
    )
    added.add_argument("reason", help="stop reason; see the investigation reference")
    added.add_argument("--note", default="")

    added = command(
        "components",
        _components,
        "show this installation's components, or add gpu or piccolo",
    )
    added.add_argument("action", nargs="?", choices=["add"])
    added.add_argument("name", nargs="?", choices=["gpu", "piccolo"])
    added = command("plugins", _plugins, "list the job environment's plugins, or add or remove one")
    added.add_argument("action", nargs="?", choices=["add", "remove"])
    added.add_argument(
        "target", nargs="?", help="add: a project directory or wheel; remove: the plugin's name"
    )
    added = command(
        "remove", _remove, "delete an installed version that no process, launch or job uses"
    )
    added.add_argument("version")
    added = command(
        "setup-project",
        _setup_project,
        "prepare a research project directory for an agent runtime",
    )
    added.add_argument("directory", type=Path)
    added.add_argument(
        "--runtime",
        help="comma-separated runtimes: claude, codex, cursor, other (a refresh uses the recorded)",
    )
    added.add_argument("--device", help="auto (default), cpu, or a GPU UUID")
    added.add_argument(
        "--agent-command-privilege",
        choices=["none", "on-request"],
        help="whether the agent may run the user's decision commands when asked (default none)",
    )
    added.add_argument(
        "--refresh", action="store_true", help="move the project to this installation"
    )
    return parser


def _main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return 0
    from entanglix import installation
    from entanglix.runner import failure_message

    try:
        # Removal takes no use lock, so a version can remove itself.
        if args.command != "remove":
            installation.hold_use_lock()
        if args.command != "setup-project":
            # Attempts, investigations, proposals and runs roots belong to one installation;
            # authored inputs may live anywhere.
            installation.check_project_paths(
                getattr(args, name)
                for name in ("run", "runs_root", "investigation", "proposal")
                if getattr(args, name, None) is not None
            )
        result = args.run_command(args)
    except (OSError, ValueError, RuntimeError, KeyError, MemoryError) as exc:
        invalid = {"validate": "invalid system: ", "validate-dataset": "invalid dataset: "}
        prefix = "" if isinstance(exc, MemoryError) else invalid.get(args.command, "")
        print(f"entanglix: {prefix}{failure_message(exc)}", file=sys.stderr)
        return 64
    # A command that has printed its own text returns nothing.
    if result is not None:
        print(json.dumps(result, default=str, indent=2))
    return result.get("exit_code", 0) if "detach" in args else 0
