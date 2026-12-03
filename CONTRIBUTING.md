# Contribution Guidelines

Thank you for considering contributing to Giga! We value your input and aim to make the contribution process as accessible and transparent as possible. Whether you're interested in reporting bugs, discussing code, submitting fixes, proposing features, becoming a maintainer, or engaging with the Giga community, we welcome your involvement.

## Adding a dataset

A dataset published as files is a handler. A dataset served as a query is a fetcher. The handler base, including the search key and the search geometry, is documented in the API reference: [Handler base](https://unicef.github.io/giga-spatial/latest/api/handler-base/). That section is for contributors to this repository. It is not a stable API for other packages.

Where a new dataset goes:

- A handler goes in `gigaspatial/handlers/`. Add its config, downloader, reader, and handler to the dictionary in `gigaspatial/handlers/__init__.py`, and the handler alone to the one in `gigaspatial/__init__.py`.
- A fetcher goes in `gigaspatial/fetchers/` and its class name ends in `Fetcher`. Register it in `gigaspatial/fetchers/__init__.py` and `gigaspatial/__init__.py`.
- An image downloader goes in `gigaspatial/image_downloaders/`. Add it to that package's `__all__` and to `gigaspatial/__init__.py`.

Those `__init__.py` files load names lazily. Each one also repeats its names in an `if TYPE_CHECKING:` block, and `tests/test_public_api.py` fails if the two lists differ. Code inside the package uses absolute imports (`from gigaspatial.handlers.ghsl import ...`). The reasons are in [Public import paths](https://github.com/unicef/giga-spatial/blob/main/docs/adr/0003-public-import-paths.md).

### With a coding agent

Team members can install agent skills for this repository from the team's skills repository, a submodule at `.agents/vendor/di-applied-science-skills`. From the repository root:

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
    h3==4.2.0 s2sphere==0.2.5 pytest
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

## How to Contribute to our Giga Project?

1. **Familiarize Yourself:** Before contributing, familiarize yourself with the project by reviewing the README, code of conduct, and existing issues or pull requests.
2. **Issues and Feature Requests:** Check the issue tracker for existing issues or create a new one to report bugs, suggest improvements, or propose new features.
3. **Fork and Branch:** Fork the repository and create a branch for your contribution. Branch names should be descriptive (e.g., feature/add-new-functionality, bugfix/issue-description).
4. **Code Changes:** Make changes or additions following our coding conventions and style guide. Ensure to write clear commit messages that explain the purpose of each commit.
5. **Testing:** If applicable, include tests for the changes made to ensure code reliability. Ensure existing tests pass.
6. **Documentation:** Update relevant documentation, including README files or any other necessary guides.
7. **Pull Request:** Open a pull request (PR) against the main branch. Clearly describe the changes introduced, referencing any related issues.

## Report a Bug or Suggestion

- **Bug Reports:** Help us understand and address issues by submitting detailed bug reports via GitHub issues. Include as many relevant details as possible in the provided template to expedite resolutions.
- **Suggestions:** Share your ideas, feedback, or stay updated on Giga by joining our [Discord channel]((https://discord.com/invite/NStBwE7kyv)).

## Making Changes and Pull Requests

To contribute code changes:

1. Fork the repository and create a new branch for your contribution 
>`git checkout -b 'my-contribution'`.
2. Make your changes on the created branch.
3. Commit with clear messages describing the updates.
4. Submit a pull request in the main repository, ensuring the following:
   - Clear use case or demonstration of bug fix/new feature.
   - Inclusion of relevant tests (unit, functional, and fuzz tests where applicable).
   - Adherence to code style guidelines.
   - No breaking changes to the existing test suite.
   - Bug fixes accompanied by tests to prevent regression.
   - Update of relevant comments and documentation reflecting code behavior changes.

## Contributing with an Issue

If you encounter a bug but aren't sure how to fix it or submit a pull request, you can create an issue. Issues serve as avenues for bug reports, feedback, and general discussions within the GigaSpatial GitHub repository.

## Other Ways to Contribute

Beyond code contributions:

- **Feedback and Insights:** Share your expertise and experiences related to geospatial data, school connectivity, or infrastructure mapping by contacting us at [giga@unicef.org](mailto:giga@unicef.org).
- **Documentation:** Contribute to our journey by sharing reports, case studies, articles, blogs, or surveys. Contact us to contribute and learn more via [giga@unicef.org](mailto:giga@unicef.org).
- **Designs:** If you're passionate about UI/UX, animations, graphics, tutorials, etc., contact us to create visuals for the Giga community via [giga@unicef.org](mailto:giga@unicef.org).

## Connect with Giga Contributors
Connect with fellow contributors via our Discord channel to engage with the Giga community: [Click](https://discord.com/invite/NStBwE7kyv)