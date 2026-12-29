"""Build a DNATerra source archive from the current working files."""

import argparse
import os
from pathlib import Path
import tarfile
from tempfile import NamedTemporaryFile


PROJECT = Path(__file__).resolve().parents[2]
RELEASE_FILES = ("README.md",)
RELEASE_DIRECTORIES = ("src", "reproducibility")
EMPIRICAL_SAMPLES = PROJECT / "reproducibility/01_empirical_noise/samples"
EMPIRICAL_ENVIRONMENT = PROJECT / "reproducibility/01_empirical_noise/environment"
BENCHMARK_TOOLS = PROJECT / "reproducibility/02_simulator_evaluation/related_work/tools"
PERFORMANCE_INPUT = PROJECT / "reproducibility/02_simulator_evaluation/performance/input"
ARCHIVED_TOOLS_WITHOUT_PROJECT_LICENSE = {"dna_storage_toolkit", "dna_storalator"}
GENERATED_DIRECTORIES = {".git", ".pytest_cache", "__pycache__", "mytemp", "output"}


def source_files():
    """Yield the files that belong in a standalone source release."""
    for name in RELEASE_FILES:
        yield PROJECT / name
    for name in RELEASE_DIRECTORIES:
        start = PROJECT / name
        if not start.is_dir() or start.is_symlink():
            raise ValueError(f"Expected a project directory at {start}")
        for parent, directories, files in os.walk(start, followlinks=False):
            folder = Path(parent)
            excluded = GENERATED_DIRECTORIES
            if folder == BENCHMARK_TOOLS:
                excluded = excluded | ARCHIVED_TOOLS_WITHOUT_PROJECT_LICENSE
            if folder == PERFORMANCE_INPUT:
                excluded = excluded | {"random_fasta"}
            if folder == EMPIRICAL_ENVIRONMENT:
                excluded = excluded | {".runtime"}
                files = [name for name in files if name != ".runtime"]
            if folder.parent == EMPIRICAL_SAMPLES:
                # Full sample inputs are supplied separately from the source release.
                excluded = excluded | {"inputs"}
                files = [name for name in files if name != "inputs"]
            directories[:] = sorted(set(directories) - excluded)
            for directory in directories:
                path = folder / directory
                if path.is_symlink():
                    raise ValueError(f"Release directory is a symbolic link: {path}")
            for name in sorted(files):
                path = folder / name
                if path.suffix not in {".pyc", ".pyo"}:
                    yield path


def build_archive(target: Path) -> int:
    files = sorted(source_files())
    if target in files or any(PROJECT / directory in target.parents for directory in RELEASE_DIRECTORIES):
        raise ValueError("Choose an archive path outside the source and input directories")
    required_files = ("src/cli.py", "src/config.ini", "src/LICENSE", "src/requirements.txt",
                      "src/profiles/README.md", "src/tools/build_source_release.py")
    for required in required_files:
        if PROJECT / required not in files:
            raise ValueError(f"Source release is missing {required}")
    target.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(prefix=".dnaterra-release-", dir=target.parent, delete=False) as temporary:
        staging = Path(temporary.name)
    try:
        with tarfile.open(staging, "w:gz") as archive:
            for path in files:
                if not path.is_file() or path.is_symlink():
                    raise ValueError(f"Expected a regular release file: {path}")
                member = f"dnaterra/{path.relative_to(PROJECT).as_posix()}"
                metadata = archive.gettarinfo(str(path), member)
                metadata.uid = metadata.gid = 0
                metadata.uname = metadata.gname = ""
                with path.open("rb") as stream:
                    archive.addfile(metadata, stream)
        staging.replace(target)
    finally:
        staging.unlink(missing_ok=True)
    return len(files)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-o", "--output", type=Path,
                        default=PROJECT / "mytemp/releases/dnaterra-source.tar.gz")
    args = parser.parse_args()
    count = build_archive(args.output.resolve())
    print(f"Archived {count} files to {args.output.resolve()}")


if __name__ == "__main__":
    main()
