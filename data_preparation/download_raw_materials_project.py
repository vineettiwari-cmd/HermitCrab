import os
import json
import time
from pathlib import Path
from mp_api.client import MPRester

BASE_DIR = Path.home() / "material_discovery_raw_structures"
OUTPUT_DIR = BASE_DIR / "MaterialsProject_raw"
PAGE_DIR = OUTPUT_DIR / "pages"
MANIFEST_FILE = OUTPUT_DIR / "manifest.json"

CHUNK_SIZE = 500
MAX_RETRIES = 20
RETRY_BASE_SECONDS = 10
MAX_BACKOFF_SECONDS = 600

FIELDS = [
    "material_id",
    "formula_pretty",
    "structure",
    "band_gap",
    "formation_energy_per_atom",
    "energy_above_hull",
    "is_stable",
    "density",
    "nsites",
    "symmetry",
    "volume",
]

def json_safe(value):
    if value is None:
        return None
    if hasattr(value, "model_dump"):
        return value.model_dump()
    if hasattr(value, "as_dict"):
        return value.as_dict()
    if hasattr(value, "dict"):
        return value.dict()
    return value

def document_to_dict(doc):
    return {
        field: json_safe(getattr(doc, field, None))
        for field in FIELDS
    }

def load_manifest():
    if MANIFEST_FILE.exists():
        with open(MANIFEST_FILE, "r") as f:
            return json.load(f)

    return {
        "chunk_size": CHUNK_SIZE,
        "completed_pages": [],
        "total_records": None,
        "finished": False,
    }

def save_manifest(manifest):
    temp_file = MANIFEST_FILE.with_suffix(".tmp")

    with open(temp_file, "w") as f:
        json.dump(manifest, f, indent=2)

    temp_file.replace(MANIFEST_FILE)

def get_existing_pages():
    pages = set()

    if not PAGE_DIR.exists():
        return pages

    for file in PAGE_DIR.glob("page_*.json"):
        try:
            if file.stat().st_size > 0:
                page_number = int(
                    file.stem.replace("page_", "")
                )
                pages.add(page_number)
        except Exception:
            pass

    return pages

def fetch_page(mpr, page_number):
    for attempt in range(1, MAX_RETRIES + 1):

        try:
            print(
                f"Page {page_number} | "
                f"Attempt {attempt}/{MAX_RETRIES}"
            )

            docs = mpr.materials.summary.search(
                fields=FIELDS,
                chunk_size=CHUNK_SIZE,
                num_chunks=1,
                _page=page_number,
            )

            if docs is None:
                docs = []

            records = [
                document_to_dict(doc)
                for doc in docs
            ]

            return records

        except Exception as exc:

            print(
                f"WARNING: Page {page_number} failed"
            )

            print(
                f"Error: {type(exc).__name__}: {exc}"
            )

            if attempt >= MAX_RETRIES:
                raise RuntimeError(
                    f"Page {page_number} failed "
                    f"after {MAX_RETRIES} attempts."
                ) from exc

            wait_time = min(
                RETRY_BASE_SECONDS * (2 ** (attempt - 1)),
                MAX_BACKOFF_SECONDS,
            )

            print(
                f"Waiting {wait_time} seconds "
                f"before retry..."
            )

            time.sleep(wait_time)

def save_page(page_number, records):

    page_file = (
        PAGE_DIR /
        f"page_{page_number:06d}.json"
    )

    temp_file = page_file.with_suffix(".tmp")

    with open(temp_file, "w") as f:
        json.dump(records, f)

    temp_file.replace(page_file)

    return page_file

def main():

    api_key = os.getenv("MP_API_KEY")

    if not api_key:
        raise RuntimeError(
            "MP_API_KEY is not set."
        )

    if len(api_key.strip()) != 32:
        raise RuntimeError(
            f"Invalid MP_API_KEY length: "
            f"{len(api_key.strip())}"
        )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    PAGE_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    manifest = load_manifest()
    completed_pages = get_existing_pages()

    print("=" * 80)
    print("RESUMABLE MATERIALS PROJECT DOWNLOADER")
    print("=" * 80)

    print(
        f"Output directory: {OUTPUT_DIR}"
    )

    print(
        f"Page directory: {PAGE_DIR}"
    )

    print(
        f"Records per page: {CHUNK_SIZE}"
    )

    print(
        f"Existing pages: {len(completed_pages)}"
    )

    start_page = 0

    if completed_pages:

        start_page = max(completed_pages) + 1

    print(
        f"Starting from page: {start_page}"
    )

    with MPRester(api_key) as mpr:

        page_number = start_page

        while True:

            print("\n" + "=" * 80)
            print(
                f"DOWNLOADING PAGE {page_number}"
            )
            print("=" * 80)

            records = fetch_page(
                mpr,
                page_number,
            )

            if len(records) == 0:

                print(
                    "\nEmpty page received."
                )

                print(
                    "Reached end of dataset."
                )

                manifest["finished"] = True

                save_manifest(manifest)

                break

            page_file = save_page(
                page_number,
                records,
            )

            completed_pages.add(page_number)

            manifest[
                "completed_pages"
            ] = sorted(completed_pages)

            manifest[
                "total_records"
            ] = (
                manifest.get(
                    "total_records",
                    0,
                ) or 0
            ) + len(records)

            save_manifest(manifest)

            print(
                f"Saved {len(records)} records"
            )

            print(
                f"File: {page_file.name}"
            )

            print(
                f"Completed pages: "
                f"{len(completed_pages)}"
            )

            if len(records) < CHUNK_SIZE:

                print(
                    "\nFinal partial page received."
                )

                manifest["finished"] = True

                save_manifest(manifest)

                break

            page_number += 1

    print("\n" + "=" * 80)
    print("DOWNLOAD COMPLETE")
    print("=" * 80)

    print(
        f"Completed pages: "
        f"{len(completed_pages)}"
    )

    print(
        f"Manifest finished: "
        f"{manifest['finished']}"
    )

    total_downloaded = 0

    for page_file in sorted(
        PAGE_DIR.glob("page_*.json")
    ):

        with open(page_file, "r") as f:
            records = json.load(f)

        total_downloaded += len(records)

    print(
        f"Total downloaded records: "
        f"{total_downloaded}"
    )

    print("\nRaw pages are preserved.")

if __name__ == "__main__":
    main()
