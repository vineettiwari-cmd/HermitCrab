#!/usr/bin/env python3

import csv
import json
import os
import re
import time
from datetime import datetime

import requests
from pymatgen.core import Composition


# ============================================================
# CONFIGURATION
# ============================================================

BASE_URL = "https://oqmd.org/oqmdapi/formationenergy"

OUTPUT_DIR = "oqmd_api_output"

OUTPUT_CSV = os.path.join(
    OUTPUT_DIR,
    "OQMD_COMPOSITION_PROPERTY_MASTER.csv"
)

CHECKPOINT_FILE = os.path.join(
    OUTPUT_DIR,
    "checkpoint.json"
)

LOG_FILE = os.path.join(
    OUTPUT_DIR,
    "download.log"
)

LIMIT = 100

CONNECT_TIMEOUT = 20
READ_TIMEOUT = 180

MAX_RETRIES = 8

INITIAL_BACKOFF = 5

USER_AGENT = "CrabNet-Composition-Database-Builder/1.0"


# ============================================================
# FINAL REQUIRED SCHEMA
# ============================================================

OUTPUT_COLUMNS = [
    "record_id",
    "source",
    "source_id",
    "formula",
    "formula_norm",
    "bandgap_value",
    "bandgap_fidelity",
    "formation_energy",
    "e_above_hull",
    "exfoliation_energy",
    "electron_effective_mass",
    "hole_effective_mass",
]


# ============================================================
# OQMD API FIELDS
# ============================================================

FIELDS = ",".join([
    "name",
    "entry_id",
    "formationenergy_id",
    "spacegroup",
    "natoms",
    "ntypes",
    "band_gap",
    "delta_e",
    "stability",
    "calculation_label",
    "duplicate_entry_id",
])


# ============================================================
# HELPERS
# ============================================================

def log(message):
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    line = f"[{timestamp}] {message}"

    print(line, flush=True)

    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def load_checkpoint():
    if not os.path.exists(CHECKPOINT_FILE):
        return {
            "next_url": None,
            "pages_completed": 0,
            "records_written": 0,
            "started_at": datetime.now().isoformat(),
        }

    with open(CHECKPOINT_FILE, "r", encoding="utf-8") as f:
        return json.load(f)


def save_checkpoint(state):
    temporary = CHECKPOINT_FILE + ".tmp"

    with open(temporary, "w", encoding="utf-8") as f:
        json.dump(
            state,
            f,
            indent=2
        )

    os.replace(
        temporary,
        CHECKPOINT_FILE
    )


def normalize_formula(formula):
    """
    Canonical chemical formula using pymatgen.

    Returns None if the formula cannot be parsed.
    """

    if formula is None:
        return None

    formula = str(formula).strip()

    if not formula:
        return None

    try:
        composition = Composition(formula)

        return composition.reduced_formula

    except Exception:
        return formula


def safe_float(value):
    if value is None:
        return None

    try:
        return float(value)
    except (TypeError, ValueError):
        return None


# ============================================================
# HTTP REQUEST WITH RETRIES
# ============================================================

session = requests.Session()

session.headers.update({
    "User-Agent": USER_AGENT,
    "Accept": "application/json",
})


def request_page(url):

    backoff = INITIAL_BACKOFF

    for attempt in range(1, MAX_RETRIES + 1):

        try:

            response = session.get(
                url,
                timeout=(
                    CONNECT_TIMEOUT,
                    READ_TIMEOUT
                ),
            )

            # Retry server-side failures
            if response.status_code >= 500:

                log(
                    f"HTTP {response.status_code} "
                    f"on attempt {attempt}/{MAX_RETRIES}"
                )

                if attempt < MAX_RETRIES:
                    time.sleep(backoff)
                    backoff *= 2
                    continue

                response.raise_for_status()

            response.raise_for_status()

            return response.json()

        except requests.exceptions.RequestException as exc:

            log(
                f"Request failed "
                f"(attempt {attempt}/{MAX_RETRIES}): "
                f"{repr(exc)}"
            )

            if attempt >= MAX_RETRIES:
                raise

            time.sleep(backoff)

            backoff *= 2

    raise RuntimeError("Request failed after maximum retries.")


# ============================================================
# INITIAL API URL
# ============================================================

def initial_url():

    params = (
        f"?fields={FIELDS}"
        f"&limit={LIMIT}"
        f"&offset=0"
        f"&format=json"
    )

    return BASE_URL + params


# ============================================================
# CONVERT OQMD RECORD
# ============================================================

def convert_record(row):

    entry_id = row.get("entry_id")

    formula = row.get("name")

    # OQMD standard formation-energy dataset uses
    # PAW-PBE potentials.
    #
    # calculation_label is retained only conceptually here;
    # bandgap_fidelity is the normalized fidelity field.
    bandgap_fidelity = "PBE"

    record = {
        "record_id": (
            f"OQMD_{entry_id}"
            if entry_id is not None
            else None
        ),

        "source": "OQMD",

        "source_id": entry_id,

        "formula": formula,

        "formula_norm": normalize_formula(formula),

        "bandgap_value": safe_float(
            row.get("band_gap")
        ),

        "bandgap_fidelity": bandgap_fidelity,

        "formation_energy": safe_float(
            row.get("delta_e")
        ),

        "e_above_hull": safe_float(
            row.get("stability")
        ),

        # OQMD formationenergy endpoint does not
        # expose these properties.
        "exfoliation_energy": None,

        "electron_effective_mass": None,

        "hole_effective_mass": None,
    }

    return record


# ============================================================
# MAIN DOWNLOAD
# ============================================================

def main():

    os.makedirs(
        OUTPUT_DIR,
        exist_ok=True
    )

    checkpoint = load_checkpoint()

    pages_completed = checkpoint["pages_completed"]
    records_written = checkpoint["records_written"]

    next_url = checkpoint["next_url"]

    # --------------------------------------------------------
    # Determine whether output already exists
    # --------------------------------------------------------

    output_exists = os.path.exists(
        OUTPUT_CSV
    )

    # If no checkpoint exists but output exists,
    # refuse to append blindly.
    if output_exists and not checkpoint["next_url"] and pages_completed == 0:

        raise RuntimeError(
            f"{OUTPUT_CSV} already exists but no checkpoint "
            "was found. Rename/delete it if you want to "
            "start a fresh extraction."
        )

    # --------------------------------------------------------
    # Start URL
    # --------------------------------------------------------

    if next_url is None:

        next_url = initial_url()

        log("Starting new OQMD extraction.")

    else:

        log(
            "Resuming OQMD extraction from checkpoint."
        )

    # --------------------------------------------------------
    # Open CSV
    # --------------------------------------------------------

    file_mode = "a" if output_exists else "w"

    with open(
        OUTPUT_CSV,
        file_mode,
        newline="",
        encoding="utf-8",
    ) as csv_file:

        writer = csv.DictWriter(
            csv_file,
            fieldnames=OUTPUT_COLUMNS,
        )

        if not output_exists:

            writer.writeheader()

            csv_file.flush()

        # ----------------------------------------------------
        # Main pagination loop
        # ----------------------------------------------------

        while next_url:

            log(
                f"Requesting page "
                f"{pages_completed + 1}..."
            )

            data = request_page(
                next_url
            )

            rows = data.get(
                "data",
                []
            )

            meta = data.get(
                "meta",
                {}
            )

            links = data.get(
                "links",
                {}
            )

            # ------------------------------------------------
            # Sanity checks
            # ------------------------------------------------

            if not isinstance(rows, list):

                raise RuntimeError(
                    "OQMD returned invalid 'data' field."
                )

            if len(rows) == 0:

                log(
                    "Received empty page."
                )

                break

            # ------------------------------------------------
            # Convert and write immediately
            # ------------------------------------------------

            for row in rows:

                record = convert_record(
                    row
                )

                writer.writerow(
                    record
                )

            csv_file.flush()

            # ------------------------------------------------
            # Update counters
            # ------------------------------------------------

            pages_completed += 1

            records_written += len(rows)

            # ------------------------------------------------
            # Get next page
            # ------------------------------------------------

            new_next_url = links.get(
                "next"
            )

            # ------------------------------------------------
            # Save checkpoint AFTER successful write
            # ------------------------------------------------

            checkpoint = {
                "next_url": new_next_url,
                "pages_completed": pages_completed,
                "records_written": records_written,
                "last_page_records": len(rows),
                "data_available": meta.get(
                    "data_available"
                ),
                "api_version": meta.get(
                    "api_version"
                ),
                "last_timestamp": datetime.now().isoformat(),
            }

            save_checkpoint(
                checkpoint
            )

            # ------------------------------------------------
            # Progress
            # ------------------------------------------------

            data_available = meta.get(
                "data_available"
            )

            if data_available:

                percentage = (
                    records_written
                    / data_available
                    * 100
                )

                log(
                    f"Written: {records_written:,} / "
                    f"{data_available:,} "
                    f"({percentage:.3f}%)"
                )

            else:

                log(
                    f"Written: {records_written:,}"
                )

            # ------------------------------------------------
            # Next page
            # ------------------------------------------------

            next_url = new_next_url

    log("=" * 70)
    log("OQMD EXTRACTION COMPLETE")
    log(f"Pages:   {pages_completed:,}")
    log(f"Records: {records_written:,}")
    log(f"Output:  {OUTPUT_CSV}")
    log("=" * 70)


if __name__ == "__main__":
    main()
