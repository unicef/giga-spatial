import numpy as np
import pytest

from gigaspatial.core.schemas.entity import EntityTable, GigaEntity


class SiteEntity(GigaEntity):
    site_id: str

    @property
    def id(self) -> str:
        return self.site_id


def _table(case) -> EntityTable:
    return EntityTable(
        entities=[
            SiteEntity(site_id=site_id, latitude=lat, longitude=lon)
            for site_id, lat, lon in zip(case.target_ids, case.target_lat, case.target_lon)
        ]
    )


def _ids(table: EntityTable) -> list:
    return [e.id for e in table.entities]


@pytest.mark.parametrize("query", [0, 1])
@pytest.mark.parametrize("k", [1, 2, 4, 10])
def test_get_nearest_neighbors_returns_nearest_first_on_the_sphere(great_circle_case, query, k):
    case = great_circle_case
    nearest = _table(case).get_nearest_neighbors(case.query_lat[query], case.query_lon[query], k=k)
    assert _ids(nearest) == list(case.nearest_first[query][:k])


def test_get_nearest_neighbors_on_an_empty_table_returns_an_empty_table():
    table = EntityTable(entities=[], entity_class=SiteEntity)
    assert table.get_nearest_neighbors(0.0, 0.0).entities == []
    assert table.get_nearest_neighbors(0.0, 0.0, k=1).entities == []


@pytest.mark.parametrize("lat, lon", [(np.nan, 0.0), (0.0, np.inf), (None, 0.0)])
@pytest.mark.parametrize("empty", [False, True])
def test_get_nearest_neighbors_rejects_non_finite_queries(great_circle_case, lat, lon, empty):
    tables = [EntityTable(entities=[]), EntityTable(entities=[], entity_class=SiteEntity)]
    for table in tables if empty else [_table(great_circle_case)]:
        with pytest.raises(ValueError, match="1 of 1 query rows"):
            table.get_nearest_neighbors(lat, lon)


def test_get_nearest_neighbors_sees_new_entities_after_clear_cache():
    table = EntityTable(entities=[SiteEntity(site_id="far", latitude=10.0, longitude=10.0)])
    assert _ids(table.get_nearest_neighbors(0.0, 0.0, k=1)) == ["far"]
    table.entities.append(SiteEntity(site_id="near", latitude=0.1, longitude=0.1))
    table.clear_cache()
    assert _ids(table.get_nearest_neighbors(0.0, 0.0, k=1)) == ["near"]
