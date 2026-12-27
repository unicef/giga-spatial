# Contributing

Contributions to GigaSpatial are welcome, from bug reports and documentation fixes to new datasets. This page covers how to add a dataset, how to test against the oldest supported dependencies, how the docs are published, and how to open an issue or a pull request.

## Adding a dataset

A dataset published as files is a handler. A dataset served as a query is a fetcher. The handler base, including the search key and the search geometry, is documented in the API reference: [Handler base](https://unicef.github.io/giga-spatial/latest/api/handler-base/). That section is for contributors to this repository. It is not a stable API for other packages.

Where a new dataset goes:

- A handler goes in `gigaspatial/handlers/`. Add its config, downloader, reader, and handler to the dictionary in `gigaspatial/handlers/__init__.py`, and the handler alone to the one in `gigaspatial/__init__.py`.
- A fetcher goes in `gigaspatial/fetchers/` and its class name ends in `Fetcher`. Register it in `gigaspatial/fetchers/__init__.py` and `gigaspatial/__init__.py`.
- An image downloader goes in `gigaspatial/image_downloaders/`. Add it to that package's `__all__` and to `gigaspatial/__init__.py`.

Those `__init__.py` files load names lazily. Each one also repeats its names in an `if TYPE_CHECKING:` block, and `tests/test_public_api.py` fails if the two lists differ. Code inside the package uses absolute imports (`from gigaspatial.handlers.ghsl import ...`). The reasons are in [Public import paths](https://github.com/unicef/giga-spatial/blob/main/docs/adr/0003-public-import-paths.md).

### With a coding agent

Team members can install agent skills for this repository from the team's skills repository, a private submodule at `.agents/vendor/di-applied-science-skills` that only maintainers can clone. From the repository root:

```bash
git submodule update --init
python .agents/vendor/di-applied-science-skills/install.py giga-spatial
```

The skills land in `.agents/skills/`, which Cursor and Codex read and git ignores. Invoke them by name:

- `build-handler` probes a dataset's source, decides with you whether to build a handler or a fetcher, interviews you on the design, and writes that one artifact, its registrations, and its tests.
- `judge-handler-base` reviews a new handler, or a change to the handler base, against the contract in `.agents/reference/handler-contract.md`.

The contract lives here because it describes this repository's code; update it with any change to the handler base. The skills themselves are edited in the skills repository. After the submodule moves to a newer commit, run `install.py` again with no arguments.

Tests marked `live` reach real data sources and are skipped by default. Run them with `pytest -m live`.

### Testing on minimum supported dependencies (pandas 2.2.3, CoW off)

`pyproject.toml` declares `pandas>=2.2.3` and `scipy>=1.15.1`, while modern Python 3.14 environments install pandas 3 where Copy-on-Write (CoW) is always enabled. To catch aliasing or shallow-copy issues that only appear on pandas 2 with CoW off, create a Python 3.11 environment pinned to the declared floors (`pyogrio==0.9.0` is needed for NumPy 2 ABI compatibility):

```bash
conda create -y -n gs-min-deps python=3.11 pip
conda run -n gs-min-deps pip install \
    numpy==2.2.2 pandas==2.2.3 geopandas==1.0.1 scipy==1.15.1 \
    shapely==2.0.7 networkx==3.2.1 pyarrow==17.0.0 pyproj==3.5.0 \
    pydantic==2.10.6 pydantic-settings==2.7.1 pycountry==24.6.1 \
    psutil==6.0.0 tqdm==4.65.0 requests==2.32.4 urllib3==1.26.20 \
    httpx==0.27.0 s3fs==2024.12.0 rasterio==1.3.10 pyogrio==0.9.0 \
    beautifulsoup4==4.12.0 lxml==5.0.0 plotly==5.24.0 mercantile==1.2.1 \
    h3==4.5.1 s2sphere==0.2.5 pytest
conda run -n gs-min-deps pip install --no-build-isolation --no-deps -e .
```

Run the spatial network test suite with CoW off:

```bash
conda run -n gs-min-deps pytest tests/processing/test_spatial_network_*.py tests/processing/test_connection_planning.py
```

Note that `networkx==3.2.1` has an upstream `KeyError: 'length'` bug in `_mehlhorn_steiner_tree` when `weight="length"`, which affects the two `networkx` Steiner-tree comparison tests (`test_steiner_matches_networkx` and `test_rooted_tree_matches_networkx_on_the_virtual_root_graph`); `networkx>=3.3` does not have this issue.

## Publishing the docs

Docs versions are the package version's minor. A release `0.11.1` updates the `0.11` docs and points `latest` at them. It does not create a `0.11.1` site. From a checkout of that release, with mike installed:

```bash
python docs/scripts/publish_docs.py --push
```

That deploys the docs, writes `robots.txt` and the root sitemap with `/latest/` URLs, and points every version's canonical URL at `/latest/`.

`docs/llms.txt` and `docs/llms-full.txt` are written by hand; the docs build only copies them. Check both against `gigaspatial/__init__.py` and `mkdocs.yml` before each release.

The agent skill in `gigaspatial/skills/gigaspatial/` is also written by hand, and it ships in the wheel. Before each release, check its examples, defaults, and pitfalls against the code. `tests/test_packaged_skill.py` checks names, arguments, and the wheel, but not whether the advice is still right.

## Issues and pull requests

Report bugs and suggest features in [GitHub Issues](https://github.com/unicef/giga-spatial/issues). For a bug, include the GigaSpatial version, the code you ran, and the full traceback.

To change code or docs:

1. Fork the repository and create a branch off `main`.
2. Make your change, with tests for new behaviour or a fixed bug.
3. Run `pytest` and check that the suite passes.
4. Update the docs the change affects: the docstrings, the pages under `docs/`, and `CHANGELOG.md`.
5. Open a pull request against `main` that says what changed and why, and links the related issue.

Everyone taking part is expected to follow the [Code of Conduct](https://github.com/unicef/giga-spatial/blob/main/CODE_OF_CONDUCT.md).
