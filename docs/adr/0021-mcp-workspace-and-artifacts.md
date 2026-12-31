# MCP tools return a summary of each result, and the rows stay in the workspace

The MCP server works in one folder, the workspace, which the user names when starting it. Each tool writes its result there as an artifact and returns the artifact's URI with a summary: the schema, row count, CRS, units, bounding box, and column statistics. Clients read the same summary as a standard MCP resource at `gigaspatial://artifacts/<id>`. Neither route returns rows of a user's file.

A model's context may be sent to a third party, and users will analyse files they cannot share, such as customer or facility lists. A prompt that asks the model to be careful does not enforce anything. If no response contains the user's rows, the model cannot pass them on.

An artifact is private when any of its inputs is a file from the user. A private summary lists the values of a column only if the column has at most 20 distinct values and each appears in at least 5 rows. It gives the sum, mean, and median of a numeric column only if the column has at least 5 values, never gives the minimum or maximum, and rounds the bounding box outwards to 0.1 degrees.

Results made only from public datasets keep full summaries. For these, `build_h3_view` also returns the five cells with the highest values, so that "where do most people live?" can be answered.

## Considered options

- **Returning the first few rows.** Rejected: five rows of a facility list are five real facilities.
- **Returning rows through `resources/read` only.** Rejected: many clients put resource contents into the model's context, so this would undo the rule for tools.
- **Top cells for private results too.** Rejected: over an area that a user drew, they show where in that area the values are.
- **Leaving the median out, as the minimum and maximum are.** Rejected: "how far is the typical school?" is a common question, and distances and populations are skewed, so the mean answers it badly.
- **File paths in place of URIs.** Rejected: absolute paths reveal user names and folder names, and a model can alter a path. An ID that does not exist fails.
- **Random IDs.** Rejected: a retry would create a second copy. The ID is a hash of the tool, its arguments, its inputs' contents, and the library version, so the same request gives the same artifact.
- **Allowing any path the user can read.** Rejected: a repository often holds credentials beside its data. The server opens user files only in the workspace's `inputs/` folder.

## Consequences

- A client that shows tables or maps reads the data file from the workspace itself, using the relative path in the summary.
- Column names of private files do reach the model, because it needs them to choose a column. Names that are longer than 64 characters or have control characters become `column_1`, `column_2`, and so on.
- When a private column has an odd number of values, its median is the exact value of one row. The summary does not say which. The minimum of 5 values limits this but does not remove it.
- Error messages never contain cell values or absolute paths (amended by [ADR 0025](0025-mcp-boundary-selection.md): they may contain cleaned names and IDs from manifest datasets of kind `boundary`). This includes messages from pandas and GDAL, which the server replaces with its own. The server's stderr may still contain them, in a traceback, so a client must not send it to a model.
- Error hints may suggest a fix for malformed input, but must not tell the model to replace a value the user chose; they tell it to explain why and ask before changing it.
- `LocalDataStore(base_path=...)` confines paths, and the server adds checks for symlinks and for the companion files of a Shapefile.
- Artifacts are written to a temporary folder and then renamed, so a stopped run leaves no half-written artifact. The server does not delete artifacts.
