# Each MCP artifact has a Python script made from the step that produced it

Each tool call is stored as a typed step: the tool, its checked arguments, and its inputs. The tool runs from that step, and a template turns the same step into `script.py`, saved with the artifact. The script covers the whole chain, so the script of an enriched table also reads the file it came from. No model writes any part of it.

Generated code that calls a small library often uses names that do not exist, and the reader cannot tell until it fails. A worse case is a script that runs but does something other than what the tool did. The tool and the script share one step, and tests run the script and check that the two agree.

A script has one block of imports, one block of constants, and one named variable per artifact. It uses only the public import paths of [ADR 0003](0003-public-import-paths.md).

## Considered options

- **Asking the model to write the script.** Rejected: it would need its own validation, and it could still differ from what the tool computed.
- **Model-written code checked against the installed package's signatures.** Rejected: signatures show that a call is valid, but not that it is the right one. No interface is reserved for this.
- **A script per tool call, joined by the client.** Rejected: every client would have to write the same joining code, and repeated imports and constants make the result hard to read.
- **Exporting a notebook.** Rejected: a script is easier to test and compare, and it opens in a notebook editor.

## Consequences

- Tests run every exported script and compare its output with the tool's. A template that falls behind the library fails there.
- Each new tool needs a template in the same pull request.
- Scripts use paths relative to the workspace, so they run from that folder. A script for a private artifact contains the file and column names, but no rows.
- The script names the library version that made it. Another version may give different numbers.
- TODO: decide how to state the licence of exported scripts, so that users know what they may do with them. This needs a legal check.
