"""Check source and built release metadata, without contacting PyPI or Zenodo."""

import argparse
import ast
from email import policy
from email.parser import BytesParser
from pathlib import Path, PurePosixPath
import re
import tarfile
import tomllib
import zipfile

import yaml

ROOT = Path(__file__).resolve().parents[1]


def require(condition, detail):
    if not condition:
        raise SystemExit(detail)


def distribution_metadata(path):
    def read_one(names, read, filename, location):
        matches = [
            name for name in names
            if location(PurePosixPath(name)) and PurePosixPath(name).name == filename
        ]
        require(len(matches) == 1, f"{path}: expected exactly one {filename}, got {matches}")
        return BytesParser(policy=policy.default).parsebytes(read(matches[0]))

    if path.suffix == ".whl":
        with zipfile.ZipFile(path) as archive:
            return read_one(
                archive.namelist(), archive.read, "METADATA",
                lambda name: len(name.parts) == 2 and name.parent.suffix == ".dist-info",
            )

    require(path.name.endswith(".tar.gz"), f"{path}: expected a .whl or .tar.gz")
    with tarfile.open(path, "r:gz") as archive:
        def read(name):
            with archive.extractfile(name) as stream:
                return stream.read()

        return read_one(
            [member.name for member in archive if member.isfile()], read, "PKG-INFO",
            lambda name: len(name.parts) == 2,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifacts", nargs="+", type=Path)
    args = parser.parse_args()

    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    citation = yaml.safe_load((ROOT / "CITATION.cff").read_text(encoding="utf-8"))
    module = ast.parse((ROOT / "src/lebre/__init__.py").read_text(encoding="utf-8"))
    runtime_versions = [
        ast.literal_eval(node.value)
        for node in module.body
        if isinstance(node, ast.Assign)
        and any(isinstance(x, ast.Name) and x.id == "__version__" for x in node.targets)
    ]
    version = project["version"]
    require(runtime_versions == [version], "Runtime __version__ differs from pyproject")
    require(citation["version"] == version, "CITATION.cff version differs from pyproject")
    changelog = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    headings = re.findall(r"^## (\S+)", changelog, re.M)
    require(headings and headings[0] == version, "First CHANGELOG entry differs from pyproject")

    readme = (ROOT / project["readme"]).read_text(encoding="utf-8")
    research_url = project["urls"]["Research DOI"]
    doi = research_url.removeprefix("https://doi.org/")
    require(doi != research_url, "Research DOI must be an HTTPS doi.org URL")
    references = [item for item in citation["references"] if item.get("doi") == doi]
    require(len(references) == 1, "Research DOI differs between pyproject and CITATION.cff")
    require(citation.get("doi") != doi, "Package DOI cannot also identify the research record")
    architecture = re.search(r"\bLEBRE (v[\d.]+)\b", project["description"])
    require(architecture is not None, "Summary must name the LEBRE architecture version")
    name = architecture.group(1)
    require(re.search(rf"(?<![\w.]){re.escape(name)}(?![\w.])", references[0]["title"]) is not None,
            "Summary architecture differs from research citation")
    require(f"LEBRE {name}" in readme and research_url in readme, "README is missing research release details")
    require(f"`lebre {version}`" in readme, "README is missing the package version")

    for path in args.artifacts:
        metadata = distribution_metadata(path)
        for key, value in (
            ("Name", project["name"]),
            ("Version", version),
            ("Summary", project["description"]),
        ):
            require(metadata.get(key) == value, f"{path}: incorrect {key}")
        project_urls = metadata.get_all("Project-URL", [])
        require([field for field in project_urls if field.startswith("Research DOI,")] ==
                [f"Research DOI, {research_url}"], f"{path}: incorrect Research DOI")
        print(f"{path.name}: {version} identifies and cites LEBRE {name}")


if __name__ == "__main__":
    main()
