"""Shared pytest configuration, CLI options, and fixtures for subcad E2E suite."""

from __future__ import annotations

import socket
import sys
from pathlib import Path

import pytest

_E2E_ROOT = Path(__file__).resolve().parent
if str(_E2E_ROOT) not in sys.path:
    sys.path.insert(0, str(_E2E_ROOT))

from harness.cli import SubcadCli, resolve_subcad_bin  # noqa: E402
from harness.project_gen import ProjectFactory  # noqa: E402


def pytest_addoption(parser: pytest.Parser) -> None:
    group = parser.getgroup("subcad-e2e")
    group.addoption(
        "--desktop",
        dest="desktop",
        action="store_true",
        default=False,
        help="Enable @pytest.mark.desktop tests that launch subcad-desktop.",
    )
    group.addoption(
        "--no-desktop",
        dest="desktop",
        action="store_false",
        help="Skip @pytest.mark.desktop tests (default).",
    )
    group.addoption(
        "--e2e-port",
        dest="e2e_port",
        action="store",
        type=int,
        default=None,
        help="Explicit localhost TCP port for subcad-desktop --e2e-port.",
    )


def pytest_collection_modifyitems(
    config: pytest.Config,
    items: list[pytest.Item],
) -> None:
    if not config.getoption("desktop"):
        skip_desktop = pytest.mark.skip(
            reason="Desktop tests skipped (pass --desktop to enable)"
        )
        for item in items:
            if "desktop" in item.keywords:
                item.add_marker(skip_desktop)


@pytest.fixture(scope="session")
def e2e_root() -> Path:
    return _E2E_ROOT


@pytest.fixture(scope="session")
def fixtures_dir(e2e_root: Path) -> Path:
    return (e2e_root / "fixtures").resolve()


@pytest.fixture(scope="session")
def subcad_bin() -> Path:
    return resolve_subcad_bin()


@pytest.fixture(scope="function")
def cli(subcad_bin: Path) -> SubcadCli:
    return SubcadCli(bin_path=subcad_bin)


@pytest.fixture(scope="function")
def project_factory(tmp_path: Path, fixtures_dir: Path) -> ProjectFactory:
    return ProjectFactory(base_dir=tmp_path, fixtures_dir=fixtures_dir)


@pytest.fixture(scope="function")
def tmp_project(project_factory: ProjectFactory) -> Path:
    return project_factory.create_project()


@pytest.fixture(scope="function")
def e2e_port(request: pytest.FixtureRequest) -> int:
    explicit = request.config.getoption("e2e_port")
    if explicit is not None:
        return int(explicit)
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])
