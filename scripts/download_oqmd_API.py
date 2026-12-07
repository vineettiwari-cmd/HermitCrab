#!/usr/bin/env python3

import csv
import time
from pathlib import Path

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

BASE_URL = "https://oqmd.org/oqmdapi/formationenergy"

OUT_DIR = (
    Path.home()
    / "material_discovery_gnn/data/composition/oqmd_api_raw"
)
OUT_FILE = OUT_DIR / "OQMD_API_RAW.csv"

FIELDS = [
    "name",
    "entry_id",
    "formationenergy_id",
    "duplicate_entry_id",
    "icsd_id",
    "prototype",
    "spacegroup",
    "natoms",
    "ntypes",
    "volume",
    "delta_e",
    "band_gap",
    "stability",
    "fit",
    "calculation_label",
]

PAGE_LIMIT = 500
PAUSE_SECONDS = 0.25


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    session = requests.Session()
    retries = Retry(
        total=5,
        backoff_factor=2,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=["GET"],
    )
    session.mount("https://", HTTPAdapter(max_retries=retries))

    params = {
        "fields": ",".join(FIELDS),
        "limit": PAGE_LIMIT,
        "offset": 0,
        "noduplicate": "False",
        "format": "json",
    }

    url = BASE_URL
    first_request = True
    total_written = 0
    expected_total = None

    # Write to a temporary file so an incomplete download
    # is not mistaken for a completed dataset.
    temp_file = OUT_FILE.with_suffix(".csv.part")

    try:
        with temp_file.open(
            "w", newline="", encoding="utf-8"
        ) as file:
            writer = csv.DictWriter(
                file,
                fieldnames=FIELDS,
                extrasaction="ignore",
            )
            writer.writeheader()

            while url:
                response = session.get(
                    url,
                    params=params if first_request else None,
                    timeout=(20, 180),
                )
                response.raise_for_status()
                payload = response.json()

                if "data" not in payload:
                    raise RuntimeError(
                        f"Unexpected API response: {payload}"
                    )

                meta = payload.get("meta", {})
                if expected_total is None:
                    expected_total = meta.get("data_available")

                records = payload["data"]

                for record in records:
                    writer.writerow({
                        field: record.get(field)
                        for field in FIELDS
                    })

                total_written += len(records)
                file.flush()

                print(
                    f"Downloaded {total_written:,} records"
                    + (
                        f" / {expected_total:,}"
                        if expected_total is not None
                        else ""
                    ),
                    flush=True,
                )

                next_url = payload.get("links", {}).get("next")
                if not next_url or not records:
                    break

                url = next_url
                first_request = False
                time.sleep(PAUSE_SECONDS)

        temp_file.replace(OUT_FILE)

        print("\nDownload complete.")
        print(f"Records written: {total_written:,}")
        print(f"Output: {OUT_FILE}")

        if expected_total is not None and total_written != expected_total:
            print(
                "WARNING: downloaded count differs from the API's "
                "reported total. Check pagination and API availability."
            )

    except Exception:
        print(
            f"\nDownload incomplete. Partial data is at: {temp_file}"
        )
        raise

    finally:
        session.close()


if __name__ == "__main__":
    main()
