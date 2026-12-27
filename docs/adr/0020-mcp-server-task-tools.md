# The MCP server offers six task tools, and everything else stays in Python

The optional extra `giga-spatial[mcp]` adds a local STDIO server for the Model Context Protocol (MCP). It has one tool per question a user asks: `list_catalog`, `inspect_dataset`, `build_h3_view`, `enrich_points`, `analyze_road_network`, and `evaluate_rf_link`. The first four ship first, because they need no other extra. The roads and radio tools follow. Anything the tools do not cover is done in Python, helped by the [packaged skill](0024-packaged-agent-skill.md).

Every tool definition is sent to the model before it reads the question, so their size is a cost on every request. The six tools take 1,489 tokens with the `o200k_base` tokenizer, and the first four take 708. The output schemas would add 6,157, so the server does not publish them. A test keeps `tools/list` at 2,000 tokens or fewer.

`build_h3_view` builds H3 grids only. H3, S2, and Mercator tiles number their levels differently, and one `resolution` parameter with three meanings is easy to get wrong without an error.

## Considered options

- **One tool per handler or method.** Rejected: the library exports far more than a model can choose from reliably, and the tools would change with every internal refactor.
- **A tool that runs Python.** Rejected: it would bypass every check on paths, coverage, and privacy. An agent that may run code can use the library directly.
- **A tool that runs SQL or Overpass queries.** Rejected: a query written by a model can read or fetch anything the connection allows.
- **`build_grid_view` with a `grid_type`.** Rejected for now: another grid system can be its own tool, named after the grid, if people ask for it.
- **A population resolution parameter.** Rejected: the right raster follows from the cell size. The tool uses 1 km pixels up to H3 resolution 6 and 100 m pixels from 7, and reports which it used.
- **Publishing output schemas.** Rejected: they are four times the size of everything else in the list. Results still carry structured content, and their models are in the package.
- **A separate package or repository.** Rejected: the tools call the library closely, and a release of one would often need a release of the other.

## Consequences

- The package gains no LLM SDK, agent loop, or user interface. Those belong to the MCP client.
- The `mcp` extra needs `mcp>=2.4,<3`, which needs pydantic 2.12 or later. The core library keeps its lower floor.
- `analyze_road_network` and `evaluate_rf_link` read prepared files, so they run without the `roads` and `rf` extras. Without `itur`, `evaluate_rf_link` returns a warning for each effect it leaves out.
- P.1812 does not include gas loss, so a missing `itur` does not by that fact make a P.1812 result partial. It does change where the refractivity gradient comes from, which changes the path loss, so that has its own warning.
- Every tool sets the four MCP annotation hints. Only `list_catalog` is marked read-only, because the others write an artifact to the workspace. Some clients ask the user before they run a tool that is not read-only.
- Tools answer in one call. A job interface can be added when a request takes too long for that.
- The names, parameters, and result fields are public API. Removing or renaming one follows the library's deprecation rules.
