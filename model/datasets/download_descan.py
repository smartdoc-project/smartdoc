# Download paired scan/original images from https://huggingface.co/datasets/ENCLab/DESCAN-18K.
# Run from model: python -m datasets.download_descan --pairs 8
import argparse
import io
import random
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from urllib.error import URLError
from urllib.request import Request, urlopen
from zipfile import BadZipFile, ZipFile

HUB = "https://huggingface.co/datasets/ENCLab/DESCAN-18K/resolve/main"
ARCHIVES = {"train": "Train.zip", "val": "Valid.zip", "test": "Test.zip"}
OUTPUT = Path(__file__).resolve().parents[1] / "data" / "descan-18k"


class RemoteArchive(io.RawIOBase):
    def __init__(self, url: str):
        self.name = url
        self.position = 0
        _, self.size = self.read_range(0, 0)

    def read_range(self, start: int, end: int) -> tuple[bytes, int]:
        request = Request(self.name, headers={"Range": f"bytes={start}-{end}"})
        try:
            with urlopen(request, timeout=60) as response:
                content_range = response.headers.get("Content-Range", "")
                prefix = f"bytes {start}-{end}/"
                if response.status != 206 or not content_range.startswith(prefix):
                    raise OSError(
                        f"{self.name} did not serve range {start}-{end}: HTTP {response.status}, {content_range}"
                    )
                total = int(content_range.removeprefix(prefix))
                data = response.read(end - start + 1)
        except URLError as error:
            raise OSError(f"Cannot download {self.name}: {error.reason}") from error
        if len(data) != end - start + 1:
            raise OSError(
                f"Truncated range {start}-{end} from {self.name}: received {len(data)} bytes"
            )
        return data, total

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.position

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        bases = {io.SEEK_SET: 0, io.SEEK_CUR: self.position, io.SEEK_END: self.size}
        position = bases[whence] + offset
        if position < 0:
            raise OSError(f"Negative offset {position} in {self.name}")
        self.position = position
        return position

    def readinto(self, buffer: bytearray) -> int:
        size = min(len(buffer), self.size - self.position)
        if size <= 0:
            return 0
        data, total = self.read_range(self.position, self.position + size - 1)
        if total != self.size:
            raise OSError(f"Archive size changed during download: {self.name}")
        buffer[:size] = data
        self.position += size
        return size


def extract_pairs(
    archive: ZipFile, output: Path, count: int, rng: random.Random
) -> int:
    members = {"clean": {}, "scan": {}}
    for member in archive.infolist():
        path = PurePosixPath(member.filename)
        side = path.parent.name.lower()
        if (
            side in members
            and not path.name.startswith(".")
            and path.suffix.lower() in (".tif", ".tiff")
        ):
            if path.name in members[side]:
                raise ValueError(
                    f"{archive.filename}: duplicate {side} file {path.name}"
                )
            members[side][path.name] = member

    names = sorted(members["clean"].keys() & members["scan"].keys())
    if not names:
        raise ValueError(f"{archive.filename}: no matching clean/scan files")
    unmatched = len(members["clean"].keys() ^ members["scan"].keys())
    if unmatched:
        print(
            f"{archive.filename}: skipped {unmatched} files without a counterpart",
            flush=True,
        )
    if count and count < len(names):
        names = sorted(rng.sample(names, count))

    for side, directory in (("clean", output / "clean"), ("scan", output / "noisy")):
        directory.mkdir(parents=True)
        for name in names:
            (directory / name).write_bytes(archive.read(members[side][name]))
    return len(names)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download aligned DESCAN-18K pairs.")
    parser.add_argument(
        "--pairs",
        type=int,
        default=8,
        help="Pairs per split. Use 0 with local archives for all pairs.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument(
        "--archives",
        type=Path,
        help="Directory containing the three downloaded ZIP files.",
    )
    args = parser.parse_args()
    if args.pairs < 0 or (args.pairs == 0 and not args.archives):
        parser.error(
            "--pairs must be positive for remote archives; use --archives to import all pairs"
        )
    if args.output.exists() or args.output.is_symlink():
        parser.error(f"Output already exists: {args.output}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    print(f"Seed: {args.seed}", flush=True)

    try:
        with TemporaryDirectory(prefix=".descan-", dir=args.output.parent) as temporary:
            output = Path(temporary) / "pairs"
            for split, name in ARCHIVES.items():
                print(f"Reading {name}...", flush=True)
                if args.archives:
                    stream = (args.archives / name).open("rb")
                else:
                    stream = io.BufferedReader(RemoteArchive(f"{HUB}/{name}"))
                with stream, ZipFile(stream) as archive:
                    count = extract_pairs(archive, output / split, args.pairs, rng)
                print(f"{split}: {count} pairs", flush=True)
            output.rename(args.output)
    except (OSError, ValueError, BadZipFile) as error:
        parser.exit(1, f"{error}\n")
    print(f"Saved to {args.output}")
