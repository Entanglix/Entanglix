# ADR-0009: One Input Format, Static Records, and Deferred Format Publication

**Date:** 2026-10-26, revised 2026-12-22
**Status:** Accepted
**Purpose:** fix which input format Entanglix accepts, what stays readable after an upgrade, how a version is identified, and that standalone format publication is deferred.

---

## 1. Context

Entanglix users install it, and their agent drives it through the CLI, MCP and Python. The agent reads records through Entanglix's own readers and validation. People who do not use Entanglix receive artifacts the agent hands over, such as the investigation report and check reports.

Research history outlives a release. Catalog entries cite earlier runs, investigations span upgrades, and collaborators share runs across versions.

The files differ in who writes them:
- **Inputs:** the system, simulation, sweep, control, calibration, dataset and investigation files that a user or their agent writes. Strict models read them and reject unknown fields. Their formats grow with the capabilities they describe. A run freezes the inputs it used, with the plan and sweep manifest generated from them.
- **Records:** what Entanglix writes: run records, results, arrays, check reports, and investigation and catalog records. Check reports and catalog records bind the digests of the files they cite.

The [probe](../../tests/probes/s4_formats.py) inventoried retained runs and the code that writes and reads each file ([results](../../tests/probes/s4_formats_results.json)).

## 2. Decisions

### 2.1 One input format

- **Current format only:** the code accepts the current format of each input and carries no support for earlier ones, neither version branches nor defaults for what earlier files lacked. The same holds for frozen inputs.
- **Refusal:** an outdated file is refused by its version line, and the diagnostic names the current code. A job's protocol file is checked before a GPU is acquired; the system file is checked when the model is built, after it.
- **Conversion:** the user's agent converts an outdated file from the current references and examples, which show only the current format.
- **Different uses** are told apart by a file's contents, never by its version.

**Rationale:** supporting earlier formats makes the code and its tests grow with every release. An agent can read the references and convert a file once, so the code need not.

### 2.2 Static records

- **Changed only at a major release:**
  - the run folder and its records: run information, results and check reports;
  - result arrays, as NPZ files in GHz and ns;
  - pulse arrays: times, amplitudes, channel names and interpolation kind;
  - investigation and catalog records.
- **Readable:** an earlier run's records can be inspected whatever its input format. The pulse of a control run can also be staged, or start a new solve.
- **Refused:** whatever parses a run's outdated frozen inputs: checking it, rerunning it, staging or promoting its device, and promoting a control run's pulse. An earlier study is verified by running it again in the current format and comparing with the retained results.
- **Investigations** continue with converted inputs under a newly approved revision, because converted files have new digests.
- **Records are never rewritten.**

**Rationale:** users keep their research history across upgrades, so results have to stay readable. Keeping their formats still provides that without code for earlier versions. Rewriting a file would break the evidence that cites its digest.

### 2.3 Version identity

- **Inputs:** `format_version`, one code shared by every input kind. It names the release that last changed an input format, so a release that changes none keeps it.
- **Records:** `record_version`. Formats that historically omitted it, namely protocol results, sweep point results, the calibration assignment, the launch attempt and the abort request, are implicitly version 1. Their first incompatible revision carries an explicit version. Existing version fields remain required.
- **Arrays:** the version of the spec or record that names the archive.
- **What changes a version:** a field removed, renamed, retyped or newly required, or a changed meaning. An added optional field keeps the version and is recorded in the release notes.

**Rationale:** one shared code tells a user whether their files fit an installation, and which release they belong to. In records, absence identifies version 1 without a writer change, and records that already carry the field keep requiring it.

### 2.4 Deferred format publication

- Entanglix does not ship standalone schemas, array descriptors or reply schemas for its files until a consumer needs them.
- CLI/MCP interfaces, and public schemas where provided, keep declaring versions and compatibility expectations. The field references document the records, and the system schema is committed with its model.
- The generated control problem remains ProblemSpec OSS at its recorded amicode revision ([ADR-0005](0005-control-problems-and-solvers.md)).

**Rationale:** no identified consumer currently requires standalone schemas. They could help installed users too, but schemas for every record, array and reply would need models kept in step with each writer and definitions for every command and tool, and that maintenance is not justified now. An installed user's agent can use Entanglix's readers and validation, and people without Entanglix receive reports.

## 3. Alternatives not adopted

| Alternative | Reason |
|---|---|
| Supporting every earlier input format | Version branches and their tests accumulate with each release |
| A converter, or conversion hints for each earlier version | Grows the same way; the references and examples already show the current format |
| A separate version number for each input kind | Several numbers to track, none of which says which release a file belongs to |
| Package-shipped schemas for every input, record, array and reply, with a test of a program that cannot import Entanglix | No identified consumer requires them; models parallel to the writers would need maintenance |
| Adding `record_version = 1` to the historically unversioned records | Absence already identifies version 1; the field arrives with the first incompatible revision |
| Implicit version 1 for every record | Would weaken records whose readers already require the field |
| Rewriting historical records | Breaks the digests that check reports and catalog records bind |
| Forward compatibility | Strict readers reject unknown fields; promising it would forbid additive changes |

## 4. Consequences

- **Contract:** §2 states implicit version 1 for the historically unversioned formats. §8 states that CLI/MCP interfaces, and public schemas where provided, declare versions; the single input format; the static records; and what is refused for an earlier run. Its "Objects and interfaces" evidence adds a regression test that an earlier release's run stays readable.
- **Operational references:** the run reference states the input code, the static records, what an earlier run still allows and the implicit version 1. Every reference shows only the current format.
- **README:** a release note for the input code, the conversion of earlier files, and what an earlier run still allows.
- **Tests:** every input kind takes only the current code; an outdated CUDA protocol file is refused before a GPU is chosen; a run rewritten as an earlier release wrote it stays readable with its check outcomes, and its checks, rerun and device are refused; an outdated control run's pulse is staged and starts a solve, and its promotion is refused; an outdated device that a script run staged is not promoted.
