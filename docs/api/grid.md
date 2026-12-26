# Grids

A grid system partitions geography into cells. A generator maps datasets onto those cells. `H3ViewGenerator` uses `H3Hexagons`. You only need these classes when you want the cells themselves.

```python
from gigaspatial import H3Hexagons, S2Cells, MercatorTiles
from gigaspatial.grid import CountryH3Hexagons
```

`filter_hexagons`, `filter_cells` and `filter_quadkeys` accept any iterable of IDs, including a generator. Each filter reads the input once and returns a new grid with the matching IDs.

::: gigaspatial.grid.h3.H3Hexagons
    options:
      show_source: false

::: gigaspatial.grid.s2.S2Cells
    options:
      show_source: false

::: gigaspatial.grid.mercator_tiles.MercatorTiles
    options:
      show_source: false
