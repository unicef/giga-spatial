# MCP tools select one administrative boundary by name, and errors may name public boundaries

Status: Accepted. Amends the rule on error messages in [ADR 0021](0021-mcp-workspace-and-artifacts.md).

`build_h3_view` takes an optional `boundary_name`, which limits the count to one boundary of the `area` dataset, such as City of Kigali in `geoboundaries-rwa-adm1`. Without it, the tool merges all boundaries of the dataset, as before. `list_catalog` lists the names in each boundary dataset that has two or more, and `boundary_name` accepts a name or a `boundary_id`.

Most questions are about a city, district, or province. Before this, the only ways to count inside one were a dataset with a single boundary or a polygon file from the user.

A `boundary_id` must match exactly. A name matches if it differs only in case, accents, or spacing. A partial name is an error that suggests the closest names. A single partial match can be the wrong place: among the geoBoundaries ADM1 names, "Mexico" matches only New Mexico, and "Wales" only New South Wales. Selecting it would give a believable total for a place nobody asked about.

ADR 0021 says that error messages never contain cell values, and a boundary name is one. Errors may now contain names and IDs from manifest datasets of kind `boundary`, after cleaning. Nothing from `inputs/` or from an artifact made from it is included. These errors never repeat the input they reject.

Names come from outside data and reach the model, so they are cleaned first. Text that was UTF-8 but was read as Latin-1 is repaired, if the whole name converts back exactly and no control characters remain. Then format characters are dropped and whitespace is collapsed. A name that is longer than 64 characters or has a character outside a short list is replaced by its `boundary_id`. In the `list_catalog` listing only, a name that occurs twice is replaced by the `boundary_id` of each boundary. Matching by that name still finds both and returns an error with their IDs and areas.

## Considered options

- **A composite `area`, such as `<dataset_id>#<boundary_id>`.** Rejected: the model would have to build a string from an opaque 23-digit ID, and a `dataset_id` may itself contain `#`. A separate parameter leaves `area` and existing calls unchanged.
- **Listing `{boundary_id, name}` for every boundary.** Rejected: over the 198 geoBoundaries ADM1 datasets, names alone take a quarter of the tokens. IDs also change between geoBoundaries releases, so a saved prompt that uses a name lasts longer.
- **Selecting the only boundary that contains a partial name.** Rejected for the reason above. Failing costs one more call.
- **Errors that name no boundaries.** Rejected: the model would have to call `list_catalog` again to correct a spelling, and that call returns the same names.
- **Listing every name.** Rejected: 82 of the 180 geoBoundaries ADM2 datasets have more than 100 boundaries, and the largest has 5,570. The list stops at 100 names, which take about 600 tokens, and says that it was cut. The largest ADM1 dataset has 83.
- **Country and admin level as manifest fields.** Rejected: the files that `fetch` writes already have them as columns, and existing manifests would lack the fields.

## Consequences

- Listing a file in the manifest declares it public. The server cannot check this. The names in a confidential boundary file added by hand would reach the model through `list_catalog` and through errors. Such a file belongs in `inputs/`.
- Cleaning limits what a hostile name can contain, but a short sentence in plain letters still passes. A client whose other tools can send data out should treat names as untrusted text.
- The repair matters in practice. It fixes 22 ADM1 names, including all 16 regions of Chile, and changes no others. It has to run before format characters are dropped, because four of those names contain a soft hyphen that is half of an "í". It affects only the names shown and matched. The data files stay as they are.
- The step stores the selected `boundary_id`, whether the caller gave a name or an ID, so both give the same artifact. Without a selection the step has no such key, and the IDs of existing artifacts do not change. The exported script selects the same boundary.
- A dataset in which any ID is missing, empty, duplicated, malformed, or equal to the name of another boundary uses `row_1`, `row_2`, and so on. These depend on the order of rows in the file, so they are stable only while the file is unchanged. A changed file has a new checksum and gives a new artifact, but a saved prompt or an old script that uses `row_3` may then select a different boundary.
- A dataset with a single boundary accepts that boundary's name, although `list_catalog` does not list it. `boundary_name` is rejected when `area` is a zones artifact, whose names come from a user's file.
- When two boundaries share a name, the error lists their IDs with their areas in km2. Iran has two called Mazandaran, of about 23,752 and 230 km2, and the IDs alone do not tell them apart.
- If the name is in another dataset of the same country, the error names that dataset, and the one with the lowest admin level number if there are several. This needs the columns `country_iso` and `admin_level`. A file without them gets no such hint.
- If a boundary name is passed as `area`, no country is known. The error then gives one dataset per country, at most three, because names repeat: Rwanda and Sri Lanka both have a Northern Province. If nothing matches, it suggests up to three similar dataset IDs.
- The new parameter and the longer descriptions take `tools/list` from 1,495 to 1,617 tokens, under the limit of 2,000 in [ADR 0020](0020-mcp-server-task-tools.md).
- One call counts inside one boundary. Several boundaries take several calls, or no `boundary_name` for all of them together.
