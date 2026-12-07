import csv
import re
from pathlib import Path

SQL_FILE = Path("/mnt/OQMD_DATA/qmdb_20260129_release.sql")
OUT_DIR = Path.home() / "material_discovery_gnn/data/composition/oqmd_raw"

TABLES = {
    "entries": [
        "id", "path", "label", "duplicate_of_id", "delta_e",
        "stability", "composition_id", "reference_id",
        "prototype_id", "ntypes", "natoms"
    ],
    "calculations": [
        "id", "configuration", "label", "entry_id", "path",
        "composition_id", "natoms", "input_id", "settings",
        "output_id", "energy", "energy_pa", "magmom",
        "magmom_pa", "dos_id", "band_gap",
        "irreducible_kpoints", "attempt", "nsteps",
        "converged", "runtime"
    ],
    "formation_energies": [
        "id", "composition_id", "entry_id", "calculation_id",
        "description", "fit_id", "stability", "delta_e"
    ],
}

def decode_value(raw):
    raw = raw.strip()

    if raw.upper() == "NULL":
        return ""

    if len(raw) >= 2 and raw[0] == "'" and raw[-1] == "'":
        s = raw[1:-1]
        out = []
        i = 0
        escapes = {
            "0": "\0", "b": "\b", "n": "\n", "r": "\r",
            "t": "\t", "Z": "\x1a", "\\": "\\",
            "'": "'", '"': '"'
        }
        while i < len(s):
            if s[i] == "\\" and i + 1 < len(s):
                nxt = s[i + 1]
                out.append(escapes.get(nxt, nxt))
                i += 2
            elif s[i:i+2] == "''":
                out.append("'")
                i += 2
            else:
                out.append(s[i])
                i += 1
        return "".join(out)

    return raw

def parse_insert(line):
    """Yield SQL tuples from one standard mysqldump INSERT statement."""
    marker = re.search(r"\bVALUES\s*", line, flags=re.IGNORECASE)
    if not marker:
        return

    i = marker.end()
    n = len(line)

    while i < n:
        while i < n and (line[i].isspace() or line[i] == ","):
            i += 1

        if i >= n or line[i] == ";":
            break

        if line[i] != "(":
            break

        i += 1
        fields = []
        buf = []
        quoted = False

        while i < n:
            ch = line[i]

            if quoted:
                buf.append(ch)
                if ch == "\\" and i + 1 < n:
                    i += 1
                    buf.append(line[i])
                elif ch == "'":
                    if i + 1 < n and line[i + 1] == "'":
                        i += 1
                        buf.append(line[i])
                    else:
                        quoted = False
            else:
                if ch == "'":
                    quoted = True
                    buf.append(ch)
                elif ch == ",":
                    fields.append(decode_value("".join(buf)))
                    buf = []
                elif ch == ")":
                    fields.append(decode_value("".join(buf)))
                    yield fields
                    i += 1
                    break
                else:
                    buf.append(ch)

            i += 1

def main():
    if not SQL_FILE.is_file():
        raise FileNotFoundError(f"SQL dump not found: {SQL_FILE}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    writers = {}
    files = {}
    counts = {table: 0 for table in TABLES}
    insert_re = re.compile(
        r"INSERT\s+INTO\s+`(entries|calculations|formation_energies)`",
        re.IGNORECASE
    )

    try:
        for table, columns in TABLES.items():
            path = OUT_DIR / f"OQMD_RAW_{table}.csv"
            f = path.open("w", newline="", encoding="utf-8")
            files[table] = f
            writer = csv.writer(f)
            writers[table] = writer
            writer.writerow(columns)
            print(f"Output: {path}")

        total_size = SQL_FILE.stat().st_size
        next_report = 5 * 1024**3

        with SQL_FILE.open("rb") as src:
            for rawline in src:
                match = insert_re.search(rawline.decode("ascii", errors="ignore"))
                if match:
                    table = match.group(1).lower()
                    columns = TABLES[table]

                    # Standard mysqldump INSERTs have the table's
                    # columns in schema order.
                    text = rawline.decode("utf-8", errors="replace")
                    for row in parse_insert(text):
                        if len(row) != len(columns):
                            raise ValueError(
                                f"{table}: expected {len(columns)} fields, "
                                f"got {len(row)}; extraction stopped."
                            )
                        writers[table].writerow(row)
                        counts[table] += 1

                position = src.tell()
                if position >= next_report:
                    pct = 100 * position / total_size
                    print(
                        f"Scanned {position / 1024**3:.1f} GiB "
                        f"({pct:.1f}%); rows: {counts}",
                        flush=True
                    )
                    next_report += 5 * 1024**3

        print("\nExtraction finished.")
        for table, count in counts.items():
            print(f"{table}: {count:,} rows")

    finally:
        for f in files.values():
            f.close()

if __name__ == "__main__":
    main()
