"""A LocalDataStore given a base_path keeps every operation inside it."""

import os

import pytest

from gigaspatial import LocalDataStore

OPERATIONS = {
    "read_file": lambda store, path: store.read_file(path),
    "write_file": lambda store, path: store.write_file(path, b"overwritten"),
    "open_read": lambda store, path: store.open(path, "rb"),
    "open_write": lambda store, path: store.open(path, "wb"),
    "file_exists": lambda store, path: store.file_exists(path),
    "exists": lambda store, path: store.exists(path),
    "is_file": lambda store, path: store.is_file(path),
    "is_dir": lambda store, path: store.is_dir(path),
    "list_files": lambda store, path: store.list_files(path),
    "list_directories": lambda store, path: store.list_directories(path),
    "walk": lambda store, path: list(store.walk(path)),
    "remove": lambda store, path: store.remove(path),
    "rmdir": lambda store, path: store.rmdir(path),
    "mkdir": lambda store, path: store.mkdir(path, exist_ok=True),
    "copy_file_from": lambda store, path: store.copy_file(path, "copy.txt"),
    "copy_file_to": lambda store, path: store.copy_file("inside.txt", path),
}


@pytest.fixture
def base(tmp_path):
    base = tmp_path / "base"
    base.mkdir()
    (base / "inside.txt").write_bytes(b"inside")
    (tmp_path / "secret.txt").write_bytes(b"secret")
    return base


@pytest.fixture(params=["parent", "nested_parent", "absolute", "symlink"])
def escaping_path(request, base):
    outside = base.parent / "secret.txt"
    if request.param == "symlink":
        try:
            (base / "link.txt").symlink_to(outside)
        except OSError:
            pytest.skip("symlinks are not available")
    return {
        "parent": "../secret.txt",
        "nested_parent": "a/b/../../../secret.txt",
        "absolute": str(outside),
        "symlink": "link.txt",
    }[request.param]


@pytest.mark.parametrize("operation", OPERATIONS.values(), ids=OPERATIONS.keys())
def test_no_operation_leaves_the_base_path(base, escaping_path, operation):
    store = LocalDataStore(base)

    with pytest.raises(ValueError, match="outside"):
        operation(store, escaping_path)

    assert (base.parent / "secret.txt").read_bytes() == b"secret"
    assert not (base / "copy.txt").exists()


def test_a_sibling_sharing_the_base_name_as_prefix_is_outside(base):
    sibling = base.parent / "base-other"
    sibling.mkdir()

    with pytest.raises(ValueError, match="outside"):
        LocalDataStore(base).exists(str(sibling))


def test_paths_inside_the_base_work_in_every_form(base):
    store = LocalDataStore(base)

    store.write_file("sub/new.txt", "new")

    assert store.read_file("sub/../inside.txt") == b"inside"
    assert store.read_file(str(base / "inside.txt")) == b"inside"
    assert store.read_file(base / "sub" / "new.txt", encoding="utf-8") == "new"
    assert store.list_files("") == ["inside.txt"]
    assert store.list_directories(str(base)) == ["sub"]


def test_a_base_path_that_is_itself_a_symlink_works(base):
    link = base.parent / "link-to-base"
    try:
        link.symlink_to(base, target_is_directory=True)
    except OSError:
        pytest.skip("symlinks are not available")

    store = LocalDataStore(link)

    assert store.read_file("inside.txt") == b"inside"
    assert store.read_file(str(link / "inside.txt")) == b"inside"


@pytest.mark.parametrize("base_path", ["", "."])
def test_an_empty_or_dot_base_path_confines_to_the_current_directory(
    base, monkeypatch, base_path
):
    monkeypatch.chdir(base)
    store = LocalDataStore(base_path)

    assert store.read_file("inside.txt") == b"inside"
    with pytest.raises(ValueError, match="outside"):
        store.read_file("../secret.txt")


def test_without_a_base_path_any_local_path_is_allowed(base, monkeypatch):
    monkeypatch.chdir(base)
    store = LocalDataStore()

    assert store.read_file("inside.txt") == b"inside"
    assert store.read_file(os.path.join("..", "secret.txt")) == b"secret"
    assert store.read_file(str(base.parent / "secret.txt")) == b"secret"
