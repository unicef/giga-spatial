"""The packaged agent skill names only what gigaspatial has, and ships in the wheel."""

import ast
import dataclasses
import importlib
import inspect
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import typing
import zipfile
from pathlib import Path

import pytest

from gigaspatial.config import ENV_FILE_VARIABLE, Config

ROOT = Path(__file__).resolve().parents[1]
SKILL_ROOT = "gigaspatial/skills/gigaspatial"
SKILL_FILES = [
    f"{SKILL_ROOT}/SKILL.md",
    f"{SKILL_ROOT}/references/grids-and-population.md",
    f"{SKILL_ROOT}/references/points-and-buildings.md",
    f"{SKILL_ROOT}/references/radio-links.md",
    f"{SKILL_ROOT}/references/road-networks.md",
]

# Names in the skill that are not gigaspatial's, and the columns or metadata keys of its outputs.
OTHER_NAMES = {
    "FileNotFoundError",
    "GeoDataFrame",
    "ValueError",
    "effective_earth_factor",  # removed legacy LOSAnalyzerConfig key documented as rejected
    "gigaspatial",
    "h",  # ITU-R P.1812 mathematical symbol for terrain elevation
    "itur",
    "osmium",
    "osmnx",
}
COLUMNS = {
    "availability_multipath_only",
    "building_count",
    "building_within_1000m",
    "dcr_km",
    "dct_km",
    "distance",
    "distance_km",
    "dn_source",
    "gas_skipped",
    "geoclimatic_source",
    "kind",
    "length",
    "maxspeed",
    "nearest_building_distance",
    "nearest_building_distance_m",
    "nearest_building_id",
    "origin",
    "origin_id",
    "origin_lat",
    "origin_lon",
    "poi_id",
    "population",
    "rain_skipped",
    "speed_kph",
    "target",
    "target_id",
    "target_lat",
    "target_lon",
    "travel_time",
    "x",
    "y",
    "zone",
    "zone_id",
}

PYTHON_BLOCK = re.compile(r"```python\n(.*?)```", re.DOTALL)
ANY_BLOCK = re.compile(r"```.*?```", re.DOTALL)
MODULE_PATH = re.compile(r"(?<![\w/.-])gigaspatial(?:\.\w+)+")
INLINE_CODE = re.compile(r"`([^`\n]+)`")
# name, Class.member, name(...), or name=value
NAME = re.compile(r"([A-Za-z_]\w*)(?:\.(\w+))?(\(.*\)|=.*)?")


def _resolve(path):
    """Import the object at a dotted path such as ``gigaspatial.mcp``."""
    module, _, name = path.rpartition(".")
    try:
        return importlib.import_module(path)
    except ModuleNotFoundError:
        return getattr(importlib.import_module(module), name)


def _import_stmt(obj, name):
    return f"from {obj.__module__} import {name}"


def _check_code(code):
    """Check the imports, members, and arguments of one example; return its imports."""
    tree = ast.parse(code)
    imported, instances = {}, {}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module.split(".")[0] == "gigaspatial":
            for alias in node.names:
                imported[alias.asname or alias.name] = _resolve(f"{node.module}.{alias.name}")
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Call):
            target_id = node.targets[0].id if isinstance(node.targets[0], ast.Name) else None
            if target_id is None:
                continue
            cls = imported.get(getattr(node.value.func, "id", None))
            if inspect.isclass(cls):
                instances[target_id] = cls
            elif isinstance(node.value.func, ast.Attribute):
                owner = imported.get(getattr(node.value.func.value, "id", None))
                if inspect.isclass(owner) and hasattr(owner, node.value.func.attr):
                    instances[target_id] = owner
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and getattr(node.value, "id", None) in instances:
            getattr(instances[node.value.id], node.attr)
        if isinstance(node, ast.Call):
            func, receiver = node.func, []
            if isinstance(func, ast.Name) and func.id in imported:
                target = imported[func.id]
            elif isinstance(func, ast.Attribute) and getattr(func.value, "id", None) in instances:
                target, receiver = getattr(instances[func.value.id], func.attr), [None]
            elif isinstance(func, ast.Attribute) and getattr(func.value, "id", None) in imported:
                target = getattr(imported[func.value.id], func.attr)
            else:
                continue
            inspect.signature(target).bind(
                *receiver, *node.args, **{keyword.arg: None for keyword in node.keywords}
            )
    return imported


def _collect_class_members(obj, names):
    members = {name: getattr(obj, name) for name in dir(obj) if name[0] != "_"}
    names.update(members)
    if hasattr(obj, "model_fields"):
        names.update(obj.model_fields)
    if dataclasses.is_dataclass(obj):
        names.update(f.name for f in dataclasses.fields(obj))
    return members


def _members_and_parameters(objects):
    names = set()
    return_types = set()
    for obj in objects:
        members = _collect_class_members(obj, names)
        for function in [obj, *filter(inspect.isfunction, members.values())]:
            try:
                names.update(inspect.signature(function).parameters)
            except (TypeError, ValueError):
                pass
            if inspect.isfunction(function):
                try:
                    ret = typing.get_type_hints(function).get("return")
                except Exception:
                    ret = None
                if inspect.isclass(ret) and ret.__module__.startswith("gigaspatial."):
                    return_types.add(ret)
    for ret_cls in return_types:
        _collect_class_members(ret_cls, names)
    return names


def _check_inline_object_ref(obj, name, member, rest, span, unknown):
    if member:
        if not hasattr(obj, member):
            unknown.append(span)
        elif rest and rest != "()":
            _check_code(f"{_import_stmt(obj, name)}\n{name}.{member}{rest}")
    elif rest and rest != "()":
        _check_code(f"{_import_stmt(obj, name)}\n{name}{rest}")


@pytest.mark.parametrize("skill_file", SKILL_FILES)
def test_every_name_in_the_skill_exists(skill_file):
    import gigaspatial

    text = (ROOT / skill_file).read_text(encoding="utf-8")
    for path in MODULE_PATH.findall(text):
        _resolve(path)

    objects = {}
    for code in PYTHON_BLOCK.findall(text):
        objects.update(_check_code(code))

    settings = {field.alias for field in Config.model_fields.values()} | {ENV_FILE_VARIABLE}
    unknown, lowercase = [], set()
    for span in INLINE_CODE.findall(ANY_BLOCK.sub("", text)):
        if span.startswith("from gigaspatial"):
            objects.update(_check_code(span))
        match = NAME.fullmatch(span)
        if not match or match[1] in OTHER_NAMES | COLUMNS:
            continue
        name, member, rest = match.groups()
        if name in gigaspatial.__all__:
            if member:
                objects.update(_check_code(f"from gigaspatial import {name}"))
                if not hasattr(objects[name], member):
                    unknown.append(span)
                elif rest and rest != "()":
                    _check_code(f"from gigaspatial import {name}\n{name}.{member}{rest}")
            else:
                objects.update(_check_code(f"from gigaspatial import {name}\n{name}{rest or ''}"))
        elif name in objects:
            _check_inline_object_ref(objects[name], name, member, rest, span, unknown)
        elif name[0].isupper():
            # Also allow documented public exports of subpackages referenced in this file.
            subpkg_obj = None
            for path in MODULE_PATH.findall(text):
                mod = _resolve(path)
                if inspect.ismodule(mod) and hasattr(mod, name):
                    subpkg_obj = getattr(mod, name)
                    objects[name] = subpkg_obj
                    break
            if subpkg_obj is not None:
                _check_inline_object_ref(subpkg_obj, name, member, rest, span, unknown)
            elif name not in settings:
                unknown.append(span)
        elif not member:  # a lowercase name with a dot is a file, such as clinics.csv
            lowercase.add(name)
    unknown += sorted(lowercase - _members_and_parameters(objects.values()))

    assert unknown == []
    assert objects, "no gigaspatial name was found, so nothing was checked"


def _build(kind, source, out_dir):
    """Build with the installed setuptools, so nothing is downloaded."""
    code = f"import sys; from setuptools import build_meta as b; b.build_{kind}(sys.argv[1])"
    subprocess.run(
        [sys.executable, "-c", code, str(out_dir)],
        cwd=source,
        check=True,
        capture_output=True,
        text=True,
    )


@pytest.fixture(scope="module")
def built_wheel(tmp_path_factory):
    """A wheel built from the sdist, which was built from a copy of the repository."""
    tmp = tmp_path_factory.mktemp("build")
    source, dist = tmp / "source", tmp / "dist"
    source.mkdir()
    dist.mkdir()
    for name in ("pyproject.toml", "MANIFEST.in", "README.md", "LICENSE", "NOTICE"):
        shutil.copy(ROOT / name, source)
    shutil.copytree(
        ROOT / "gigaspatial",
        source / "gigaspatial",
        symlinks=True,
        ignore=shutil.ignore_patterns("__pycache__"),
    )

    _build("sdist", source, dist)
    (sdist,) = dist.glob("*.tar.gz")
    with tarfile.open(sdist) as archive:
        archive.extractall(tmp / "sdist", filter="data")
    (unpacked,) = (tmp / "sdist").iterdir()

    _build("wheel", unpacked, dist)
    (wheel,) = dist.glob("*.whl")
    return wheel


def test_the_wheel_contains_only_the_skill_files_as_markdown(built_wheel):
    with zipfile.ZipFile(built_wheel) as archive:
        markdown = [name for name in archive.namelist() if name.endswith(".md")]
    assert sorted(markdown) == SKILL_FILES


def test_the_skill_is_readable_from_the_installed_wheel(built_wheel, tmp_path):
    with zipfile.ZipFile(built_wheel) as archive:
        archive.extractall(tmp_path)
    code = (
        "import importlib.resources, json, sys, gigaspatial; "
        "package = importlib.resources.files('gigaspatial'); "
        "texts = [package.joinpath(*name.split('/')[1:]).read_text(encoding='utf-8') "
        "for name in sys.argv[1:]]; "
        "print(json.dumps([gigaspatial.__file__, texts]))"
    )
    result = subprocess.run(
        [sys.executable, "-W", "ignore", "-c", code, *SKILL_FILES],
        cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": str(tmp_path)},
        capture_output=True,
        text=True,
        check=True,
    )
    imported_from, texts = json.loads(result.stdout)
    assert Path(imported_from).resolve().is_relative_to(tmp_path.resolve())
    assert texts == [(ROOT / name).read_text(encoding="utf-8") for name in SKILL_FILES]
