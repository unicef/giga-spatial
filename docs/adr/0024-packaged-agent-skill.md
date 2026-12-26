# The agent skill ships inside the package

GigaSpatial publishes one skill for coding agents, at `gigaspatial/skills/gigaspatial/SKILL.md`. It is part of the wheel, so the skill an agent reads matches the version that is installed. The copy in the package is the only one.

The library is before 1.0 and its API still changes. A skill read from the `main` branch can describe methods that the installed release does not have.

`SKILL.md` is short: when to use the library, the rules that apply to every workflow, and a table of which reference file to read. Each workflow has one reference file, so an agent reads only the one it needs.

## Considered options

- **A `skills/` folder at the top of the repository.** Rejected: tools that install skills from GitHub find it more easily, but it is not in the wheel, so its version can differ from the installed one.
- **Both places, copied or linked.** Rejected: copies drift apart, and symlinks do not survive a wheel or a Windows checkout reliably.
- **One skill per workflow.** Rejected for now: an agent picks a skill from its one-line description, and several similar descriptions make that harder. One skill can be split later.
- **Helper scripts in the first version.** Rejected: there is no evidence yet of a step that agents get wrong often enough to need one.

## Consequences

- `pyproject.toml` needs a package-data entry and `MANIFEST.in` needs a line for Markdown files, because it includes only `*.py` from the package today. A test checks that the built wheel contains the skill.
- A test imports every GigaSpatial name that the skill mentions, so a rename that misses the skill fails.
- The release checklist in `CONTRIBUTING.md` lists the skill beside `docs/llms.txt`. The skill links to that file for the full API instead of repeating it.
- The skill covers the Python library. It mentions the MCP server only as another way to do the same tasks.
