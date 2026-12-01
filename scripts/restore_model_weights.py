"""Restore and verify the contents of the RAG model release."""

import argparse
import hashlib
import io
import json
import re
import tarfile
from pathlib import Path, PurePosixPath
from tempfile import NamedTemporaryFile

CHUNK_SIZE = 4 * 1024**2
PART_PATTERN = re.compile(r"researchagent-weights\.tar\.part-\d{3}")


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class PartReader(io.RawIOBase):
    def __init__(self, paths):
        self.paths = iter(paths)
        self.current = None

    def readable(self):
        return True

    def readinto(self, target):
        remaining = memoryview(target)
        while remaining:
            if self.current is None:
                path = next(self.paths, None)
                if path is None:
                    break
                self.current = path.open("rb")
            length = self.current.readinto(remaining)
            if length:
                remaining = remaining[length:]
            else:
                self.current.close()
                self.current = None
        return len(target) - len(remaining)

    def close(self):
        if self.current is not None:
            self.current.close()
            self.current = None
        super().close()


def safe_output(root, name):
    path = PurePosixPath(name)
    if (
        not path.parts
        or path.parts[0] not in {"models", "artifacts"}
        or len(path.parts) < 2
        or ".." in path.parts
        or ":" in name
        or "\\" in name
    ):
        raise ValueError(f"Invalid archive path: {name}")
    destination = root.joinpath(*path.parts)
    if destination.resolve() != destination:
        raise ValueError(f"Archive path traverses a link: {destination}")
    return destination


def copy_verified(source, destination, entry):
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile(dir=destination.parent, delete=False) as output:
            temporary = Path(output.name)
            digest = hashlib.sha256()
            for chunk in iter(lambda: source.read(CHUNK_SIZE), b""):
                output.write(chunk)
                digest.update(chunk)
        if temporary.stat().st_size != entry["size"] or digest.hexdigest() != entry["sha256"]:
            raise ValueError(f"File checksum failure: {entry['path']}")
        temporary.replace(destination)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def restore(bundle, root):
    manifest = json.loads((bundle / "weights-manifest.json").read_text(encoding="utf-8"))
    if manifest["format"] != 1:
        raise ValueError("Unsupported model archive format.")
    parts = []
    for entry in manifest["parts"]:
        if not PART_PATTERN.fullmatch(entry["name"]):
            raise ValueError("Unexpected archive part name.")
        part = bundle / entry["name"]
        if part.stat().st_size != entry["size"] or sha256(part) != entry["sha256"]:
            raise ValueError(f"Archive part checksum failure: {part.name}")
        parts.append(part)

    entries = {entry["path"]: entry for entry in manifest["files"]}
    if len(entries) != len(manifest["files"]):
        raise ValueError("Duplicate manifest file names.")
    destinations = {name: safe_output(root, name) for name in entries}
    verified = set()
    with PartReader(parts) as reader, tarfile.open(fileobj=reader, mode="r|", bufsize=CHUNK_SIZE) as archive:
        for item in archive:
            if item.name not in entries or item.name in verified:
                raise ValueError(f"Unexpected archive member: {item.name}")
            entry = entries[item.name]
            destination = destinations[item.name]
            link = entry["link"]
            if link:
                if not item.islnk() or item.linkname != link or link not in verified:
                    raise ValueError(f"Invalid duplicate entry: {item.name}")
            elif not item.isfile() or item.size != entry["size"]:
                raise ValueError(f"Invalid file entry: {item.name}")
            if destination.exists():
                if (
                    not destination.is_file()
                    or destination.stat().st_size != entry["size"]
                    or sha256(destination) != entry["sha256"]
                ):
                    raise FileExistsError(f"Existing file differs from the release: {destination}")
            else:
                source = destinations[link].open("rb") if link else archive.extractfile(item)
                with source:
                    copy_verified(source, destination, entry)
            verified.add(item.name)
    if verified != entries.keys():
        raise ValueError("The archive is missing manifest entries.")
    print(f"Verified {len(verified)} restored files in {root}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path, help="Directory containing the manifest and all release parts")
    parser.add_argument("--root", type=Path, default=Path.cwd(), help="RAG project directory")
    args = parser.parse_args()
    restore(args.bundle.resolve(), args.root.resolve())


if __name__ == "__main__":
    main()
