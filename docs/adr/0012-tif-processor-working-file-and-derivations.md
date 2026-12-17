# A TifProcessor reads one working file and derives new processors

A `TifProcessor` reads exactly one working file, a stored file or a derived file, through one internal owner. `open_dataset`, worker setup, the memory estimate, and the view generators' merge of a processor list all ask that owner. A stored file in a non-local data store is copied once into a temp dir owned by the instance that needs it, so every open reads a local file. Merging, reprojecting, and clipping go through one internal derivation path. It returns a new processor that owns its derived file and carries its parent's settings and lineage. `to_crs` replaces `reproject_to`.

## Considered options

- **Stream non-local stored files through GDAL VSI or a file object.** Rejected for now: no second data store needs it, and a local copy also lets worker processes open the file by path.
- **Keep reading whole stored files into memory on every open.** Rejected: every call downloaded the file again, and every batched-sampling worker held a full copy in memory.
- **Deprecate `reproject_to` before removing it.** Rejected: the library is before 1.0 ([ADR 0003](0003-public-import-paths.md)), nothing in it calls `reproject_to`, and its `output_path` wrote to the local filesystem except when the CRS already matched.
- **A public merge of processors.** Rejected: the view generators are its only caller.
- **Restore `dataset_path` to the caller's input.** Rejected: it would change a public field's meaning, and nothing internal needs it.

## Consequences

- `BaseViewGenerator` is the only module outside `TifProcessor` that may call its private processor merge. Public generator constructors and user code use public methods only.
- `dataset_path` still names a derived file after a merge, reprojection, or clip. Internal code does not read it.
- A copy of a processor never deletes files it did not create. A processor over a stored file stays readable after `cleanup()`, and a processor over a derived file does not.
- `is_merged` and `source_count` describe the original stored files on every derived processor.

## Addendum (2026-12-17): point sampling

`sample_by_coordinates` takes `crs`, `masked`, and `band`. With `crs=None` the coordinates are in the raster's CRS, as before; any other CRS reprojects them first. `masked=True` returns `float64` with NaN wherever the dataset's mask marks the pixel (declared nodata or NaN nodata) or the point lies outside the raster. It reads the dataset's mask, not `TifProcessor`'s own nodata comparisons. In `rgba` mode it also sets the colour channels to NaN where band 4 (alpha) is 0, because a 4-band file without an alpha colour interpretation has no alpha in its mask; the alpha channel itself is never masked by alpha. In `rgb` and `rgba` mode it returns a dict of 1D `float64` arrays, where unmasked sampling still returns lists. `band` returns a 1D array in every mode. `nodata` is `Optional[float]`. Masking is opt-in because it changes both the dtype and the values callers get today.

A private `_sample_processors` samples points across several processors without merging them: tiles are tried in list order, the first valid finite value wins, tiles may be in different CRSs, and the caller cleans up. Its `extra_nodata` argument treats one more value as missing in each tile, so a tile that stores an undeclared nodata (WorldCover `0`, ETH `255`) passes the point on to the next overlapping tile. `BaseViewGenerator` and `gigaspatial.processing.rf.clutter` may call it, and it stays private for the reason the merge did: no caller outside the library needs it yet.

`map_rasters` on bare points of interest samples with `masked=True`, so nodata and points outside the raster give NaN, as buffered points and zones already did. It still merges several processors unless all of them are single-band, the effective `merge_method` is `"first"`, the effective `resampling_method` is `Resampling.nearest`, no `target_crs` or `reprojection_resolution` is passed, and no sampling keyword other than `masked` is passed; only then does it call `_sample_processors`. The effective setting is the keyword argument if given, else the first processor's. Other merge methods combine overlapping tiles and other resampling methods change pixel values, which first-valid sampling at native pixels cannot reproduce.

- **Return a masked array, as rasterio does.** Rejected: every caller that builds a table would fill NaN anyway, and the tif-processor hardening spec already set NaN as the target.
- **Merge the tiles into a derived file and sample that.** Rejected: it writes a whole raster to read a few pixels, and it fails for tiles in different CRSs.
