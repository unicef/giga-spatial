# MCP server

GigaSpatial has a local [MCP](https://modelcontextprotocol.io/) server. An MCP client can use it to count population or buildings in an area, enrich points, route over roads, and check radio links. The server works offline, on datasets you download first.

## Set it up

Install the extra, download data for a country, and start the server:

```bash
pip install "giga-spatial[mcp]"
python -m gigaspatial.mcp fetch RWA --kind boundary --kind population --data-dir data
python -m gigaspatial.mcp --workspace workspace --data-dir data
```

The server talks over standard input and output, so your MCP client normally runs the last command itself. Use absolute paths in the client's configuration.

`fetch` adds each dataset to `data/manifest.json`. The server reads that file when it starts, so restart it after a fetch. Put your own files, such as a CSV of schools, in `workspace/inputs`. `inspect_dataset` reads only that folder.

## Choose an area

`build_h3_view` counts inside an area and maps the counts onto H3 cells. The `area` is one of:

- the `dataset_id` of a boundary dataset, such as `geoboundaries-rwa-adm1`
- the URI of a zones artifact, which `inspect_dataset` makes from your own polygon file

All boundaries of the dataset are merged into one area. To count inside only one, add `boundary_name`:

```json
{
  "area": "geoboundaries-rwa-adm1",
  "boundary_name": "City of Kigali",
  "h3_resolution": 7,
  "metrics": ["population"]
}
```

`list_catalog` shows the names in each boundary dataset that has two or more, up to 100 per dataset. Names after the first 100 also work. You can pass a `boundary_id` instead, and need to when two boundaries have the same name.

Case, accents, and extra spaces do not matter, but the name must be complete. `Kigali` returns an error that suggests `City of Kigali`. `boundary_name` does not work with a zones artifact. To count inside one of your own polygons, save it as a separate file.

The area must lie fully inside the coverage of the data. If part of it is outside, the error gives the share that is outside, and nothing is counted.

## Which population raster is used

If both WorldPop rasters are in the manifest, H3 resolutions 4 to 6 use the 1 km raster and 7 to 9 use the 100 m raster. If only one covers the area, that one is used. `datasets` in the result names the raster, with its year and resolution.

The two rasters can give slightly different totals for the same area. Keep to one side of that limit when you compare areas.

## Boundary names are outside data

Boundary names come from the files in your data folder, and the model reads them. The server shows an ID in place of a name that is longer than 64 characters or contains control characters or unusual symbols. A short sentence in plain letters still gets through, so a file from an untrusted source could carry instructions to the model (prompt injection). The risk is higher when the same client has tools that send data out, such as email or web requests. Add only boundary files you trust, and review what those tools send.

Every dataset in `manifest.json` is treated as public, and its boundary names can appear in results and errors. Keep confidential boundaries in `workspace/inputs`.
