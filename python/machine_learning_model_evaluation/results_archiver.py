# Copyright (c) 2026 Freek van den Berg
"""Archive generated experiment results and remove the source directory safely."""
from pathlib import Path
import os
import shutil
import tempfile
import zipfile


class ResultsArchiver:
    """Create a ZIP archive and delete unzipped results after verification."""

    def __init__(self, compression=zipfile.ZIP_DEFLATED):
        self.compression = compression

    def zip_and_remove(self, results_directory):
        results_dir = Path(results_directory)
        if not results_dir.is_dir():
            raise FileNotFoundError(f"Results directory does not exist: {results_dir}")
        archive_path = results_dir.with_suffix(".zip")
        fd, temp_name = tempfile.mkstemp(
            prefix=f".{archive_path.stem}_", suffix=".tmp",
            dir=archive_path.parent
        )
        os.close(fd)
        temp_archive = Path(temp_name)
        try:
            with zipfile.ZipFile(temp_archive, "w", compression=self.compression) as archive:
                for file_path in sorted(results_dir.rglob("*")):
                    if file_path.is_file():
                        archive.write(file_path, arcname=file_path.relative_to(results_dir.parent))
            with zipfile.ZipFile(temp_archive, "r") as archive:
                bad_file = archive.testzip()
                if bad_file:
                    raise zipfile.BadZipFile(f"Archive verification failed: {bad_file}")
                if not archive.namelist():
                    raise ValueError(f"Results directory is empty: {results_dir}")
            temp_archive.replace(archive_path)
            shutil.rmtree(results_dir)
            print(f"Archived results: {archive_path.resolve()}")
            print(f"Removed unzipped results directory: {results_dir.resolve()}")
            return archive_path
        except Exception:
            temp_archive.unlink(missing_ok=True)
            raise
