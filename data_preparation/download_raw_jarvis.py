import os
import json
import gzip
from datetime import datetime
from jarvis.db.figshare import data

BASE = str(__import__('pathlib').Path(__file__).resolve().parents[0]) + "/"
DATASETS = {
    "JARVIS_3D": "dft_3d",
    "JARVIS_2D": "dft_2d",
}

def save_json_gz(records, path):
    with gzip.open(path, "wt", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False)

def main():
    print("=" * 80)
    print("DOWNLOADING COMPLETE RAW JARVIS DATASETS")
    print("=" * 80)

    os.makedirs(BASE, exist_ok=True)

    for dataset_name, jarvis_dataset in DATASETS.items():
        out_dir = os.path.join(BASE, dataset_name)
        os.makedirs(out_dir, exist_ok=True)

        print("\n" + "=" * 80)
        print(f"DATASET: {dataset_name}")
        print(f"OFFICIAL JARVIS NAME: {jarvis_dataset}")
        print("=" * 80)

        print("Downloading/loading official JARVIS dataset...")
        records = data(dataset=jarvis_dataset, store_dir=out_dir)

        print(f"Downloaded records: {len(records)}")

        raw_path = os.path.join(
            out_dir,
            f"RAW_{dataset_name}_COMPLETE.json.gz"
        )

        print(f"Saving complete raw records to:")
        print(raw_path)

        save_json_gz(records, raw_path)

        keys = sorted(
            {
                key
                for record in records
                for key in record.keys()
            }
        )

        jid_count = sum(
            1
            for record in records
            if record.get("jid") not in [None, ""]
        )

        atoms_count = sum(
            1
            for record in records
            if record.get("atoms") not in [None, ""]
        )

        metadata = {
            "dataset_name": dataset_name,
            "jarvis_dataset": jarvis_dataset,
            "download_timestamp_utc": datetime.utcnow().isoformat() + "Z",
            "total_records": len(records),
            "records_with_jid": jid_count,
            "records_with_atoms": atoms_count,
            "all_top_level_keys": keys,
        }

        metadata_path = os.path.join(
            out_dir,
            f"RAW_{dataset_name}_METADATA.json"
        )

        with open(metadata_path, "w", encoding="utf-8") as f:
            json.dump(
                metadata,
                f,
                indent=2,
                ensure_ascii=False
            )

        print("\nAUDIT")
        print(f"Total records      : {len(records)}")
        print(f"Records with jid   : {jid_count}")
        print(f"Records with atoms : {atoms_count}")
        print(f"Number of keys     : {len(keys)}")

        print("\nAVAILABLE KEYS:")
        for key in keys:
            print(f"  {key}")

        if len(records) > 0:
            print("\nFIRST RECORD JID:")
            print(records[0].get("jid"))

            print("\nFIRST RECORD FORMULA:")
            print(
                records[0].get(
                    "formula",
                    records[0].get("formula_reduced", "NOT FOUND")
                )
            )

            print("\nFIRST RECORD HAS ATOMS:")
            print("atoms" in records[0])

            if "atoms" in records[0]:
                atoms = records[0]["atoms"]

                if isinstance(atoms, dict):
                    print("\nATOMS KEYS:")
                    for key in sorted(atoms.keys()):
                        print(f"  {key}")

    print("\n" + "=" * 80)
    print("ALL RAW JARVIS DOWNLOADS COMPLETED")
    print("=" * 80)

if __name__ == "__main__":
    main()
