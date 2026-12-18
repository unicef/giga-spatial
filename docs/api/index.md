---
hide:
  - toc
---

# API reference

These pages list the classes and functions a caller imports. Each entry is one class or function, generated from its docstring.

Each page opens with the imports to use:

- **From `gigaspatial`**: the classes you create in a script, such as handlers, fetchers, generators, grids, and data stores.
- **From a subpackage**: their building blocks, such as a handler's config, downloader, and reader. The public subpackages are:
    - `gigaspatial.handlers`, `gigaspatial.fetchers`, and `gigaspatial.image_downloaders`
    - `gigaspatial.generators` and `gigaspatial.grid`
    - `gigaspatial.processing`, `gigaspatial.processing.elevation`, and `gigaspatial.processing.rf`
    - `gigaspatial.core.io`, `gigaspatial.core.http`, and `gigaspatial.core.schemas`

Any other module path is internal and may change between releases.

The [handler base](handler-base.md) is last. It is for adding a dataset to this library, and it is the page that explains a search key and a search geometry.

## Callers

- [Handlers](handlers.md): files kept in a data store and loaded for a source
- [Fetchers](fetchers.md): a result returned in memory, with no data-store layout
- [Generators](generators.md)
- [Grids](grid.md)
- [Data stores](data-stores.md)
- [Clients](clients.md)
- [Boundaries](boundaries.md)
- [Earth Engine](earth-engine.md)
- [Processing](processing.md)
- [RF link analysis](rf.md)
- [Spatial networks](network.md)
- [Image downloaders](image-downloaders.md)

## Adding a dataset

- [Handler base](handler-base.md)
