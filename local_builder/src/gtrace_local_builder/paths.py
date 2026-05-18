from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


LOCAL_BUILDER_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_REPO_ROOT = LOCAL_BUILDER_ROOT.parent


@dataclass(frozen=True)
class ProjectPaths:
    name: str
    root: Path

    @property
    def inputs(self) -> Path:
        return self.root / "inputs"

    @property
    def work(self) -> Path:
        return self.root / "work"

    @property
    def outputs(self) -> Path:
        return self.root / "outputs"

    @property
    def local_release(self) -> Path:
        return self.outputs / "local_release"

    @property
    def graphml(self) -> Path:
        return self.outputs / "graphml"

    @property
    def neo4j(self) -> Path:
        return self.outputs / "neo4j"


def repo_root(explicit: str | None = None) -> Path:
    return Path(explicit).resolve() if explicit else DEFAULT_REPO_ROOT.resolve()


def projects_root(workspace: str | None = None) -> Path:
    if workspace:
        return Path(workspace).resolve()
    return (LOCAL_BUILDER_ROOT / "projects").resolve()


def project_paths(project: str, workspace: str | None = None) -> ProjectPaths:
    root = projects_root(workspace) / project
    return ProjectPaths(name=project, root=root.resolve())


def config_path() -> Path:
    return LOCAL_BUILDER_ROOT / "config" / "default_config.json"


def model_path(relative_path: str) -> Path:
    return LOCAL_BUILDER_ROOT / relative_path


def example_inputs(example: str) -> Path:
    return LOCAL_BUILDER_ROOT / "examples" / example / "inputs"
