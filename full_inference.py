import os
import csv
import sqlite3
import hashlib
import time

BASE = os.path.expanduser("~/SageMaker/student_resource")

S1_FILE = os.path.join(BASE, "dataset/test/test_source1.tsv")
S2_FILE = os.path.join(BASE, "dataset/test/test_source2.tsv")
S3_FILE = os.path.join(BASE, "dataset/test/test_source3.tsv")

OUT_DIR = os.path.join(BASE, "output")
os.makedirs(OUT_DIR, exist_ok=True)

MATCH_FILE = os.path.join(OUT_DIR, "matching_results.tsv")
CAND_FILE = os.path.join(OUT_DIR, "candidate_pairs.tsv")

DB_FILE = os.path.join(BASE, "temp_matching.db")

BATCH_SIZE = 50_000


# =========================================================
# NORMALIZATION
# =========================================================

def normalize(text):
    if text is None:
        return ""

    text = str(text).lower().strip()

    replacements = {
        "&": " and ",
        ",": " ",
        ".": " ",
        "/": " ",
        "\\": " ",
        "-": " ",
        "_": " ",
        "(": " ",
        ")": " ",
        "'": "",
        '"': "",
        ":": " ",
        ";": " ",
        "#": " ",
    }

    for a, b in replacements.items():
        text = text.replace(a, b)

    return " ".join(text.split())


def hash_key(text):
    digest = hashlib.blake2b(
        text.encode("utf-8", errors="ignore"),
        digest_size=8
    ).digest()

    value = int.from_bytes(digest, "big", signed=False)

    if value >= 2**63:
        value -= 2**64

    return value


# =========================================================
# SQLITE DATABASE
# =========================================================

def create_db():
    if os.path.exists(DB_FILE):
        os.remove(DB_FILE)

    con = sqlite3.connect(DB_FILE)

    # Keep SQLite disk-backed and conservative with RAM.
    con.execute("PRAGMA journal_mode=OFF")
    con.execute("PRAGMA synchronous=OFF")
    con.execute("PRAGMA temp_store=FILE")
    con.execute("PRAGMA cache_size=-50000")

    con.execute("""
        CREATE TABLE source_records (
            key_type INTEGER NOT NULL,
            key_hash INTEGER NOT NULL,
            entity_id TEXT NOT NULL
        )
    """)

    con.execute("""
        CREATE INDEX idx_source_key
        ON source_records(key_type, key_hash)
    """)

    con.commit()

    return con


# =========================================================
# BUILD INDEX
# =========================================================

def build_index(con, source_file):
    print()
    print("=" * 70)
    print("BUILDING INDEX")
    print(source_file)
    print("=" * 70)

    start = time.time()

    cur = con.cursor()

    batch = []
    rows = 0
    keys = 0

    with open(
        source_file,
        "r",
        encoding="utf-8",
        errors="ignore"
    ) as f:

        reader = csv.DictReader(f, delimiter="\t")

        for row in reader:

            entity_id = row["entity_id"]

            name = normalize(row.get("business_name", ""))
            address = normalize(row.get("business_address", ""))

            if name:
                batch.append(
                    (1, hash_key(name), entity_id)
                )

            if address:
                batch.append(
                    (2, hash_key(address), entity_id)
                )

            rows += 1

            if len(batch) >= BATCH_SIZE:

                cur.executemany(
                    """
                    INSERT INTO source_records
                    (key_type, key_hash, entity_id)
                    VALUES (?, ?, ?)
                    """,
                    batch
                )

                con.commit()

                keys += len(batch)
                batch.clear()

                if rows % 500_000 == 0:
                    elapsed = (time.time() - start) / 60

                    print(
                        f"Rows: {rows:,} | "
                        f"Keys: {keys:,} | "
                        f"Time: {elapsed:.1f} min"
                    )

        if batch:
            cur.executemany(
                """
                INSERT INTO source_records
                (key_type, key_hash, entity_id)
                VALUES (?, ?, ?)
                """,
                batch
            )

            con.commit()

            keys += len(batch)

    elapsed = (time.time() - start) / 60

    print()
    print(
        f"Index complete: {rows:,} rows, "
        f"{keys:,} keys, "
        f"{elapsed:.1f} min"
    )


# =========================================================
# CREATE CANDIDATE DATABASE
# =========================================================

def create_candidate_db():
    candidate_db = os.path.join(
        BASE,
        "temp_candidates.db"
    )

    if os.path.exists(candidate_db):
        os.remove(candidate_db)

    con = sqlite3.connect(candidate_db)

    con.execute("PRAGMA journal_mode=OFF")
    con.execute("PRAGMA synchronous=OFF")
    con.execute("PRAGMA temp_store=FILE")
    con.execute("PRAGMA cache_size=-50000")

    con.execute("""
        CREATE TABLE candidates (
            source1_id TEXT NOT NULL,
            target_id TEXT NOT NULL,
            PRIMARY KEY (source1_id, target_id)
        )
    """)

    con.commit()

    return con, candidate_db


# =========================================================
# PROCESS ONE SOURCE
# =========================================================

def process_source(index_con, candidate_con, source_file):

    print()
    print("=" * 70)
    print("PROCESSING SOURCE")
    print(source_file)
    print("=" * 70)

    start = time.time()

    index_cur = index_con.cursor()
    candidate_cur = candidate_con.cursor()

    batch = []

    processed = 0
    candidate_links = 0

    with open(
        source_file,
        "r",
        encoding="utf-8",
        errors="ignore"
    ) as f:

        reader = csv.DictReader(f, delimiter="\t")

        for row in reader:

            target_id = row["entity_id"]

            name = normalize(
                row.get("business_name", "")
            )

            address = normalize(
                row.get("business_address", "")
            )

            # -------------------------------------------------
            # Exact normalized NAME
            # -------------------------------------------------

            if name:

                h = hash_key(name)

                index_cur.execute(
                    """
                    SELECT entity_id
                    FROM source_records
                    WHERE key_type = 1
                      AND key_hash = ?
                    """,
                    (h,)
                )

                for result in index_cur:

                    s1_id = result[0]

                    batch.append(
                        (s1_id, target_id)
                    )

            # -------------------------------------------------
            # Exact normalized ADDRESS
            # -------------------------------------------------

            if address:

                h = hash_key(address)

                index_cur.execute(
                    """
                    SELECT entity_id
                    FROM source_records
                    WHERE key_type = 2
                      AND key_hash = ?
                    """,
                    (h,)
                )

                for result in index_cur:

                    s1_id = result[0]

                    batch.append(
                        (s1_id, target_id)
                    )

            # -------------------------------------------------
            # Flush candidates periodically
            # -------------------------------------------------

            if len(batch) >= BATCH_SIZE:

                candidate_cur.executemany(
                    """
                    INSERT OR IGNORE INTO candidates
                    (source1_id, target_id)
                    VALUES (?, ?)
                    """,
                    batch
                )

                candidate_con.commit()

                candidate_links += len(batch)

                batch.clear()

            processed += 1

            if processed % 500_000 == 0:

                elapsed = (time.time() - start) / 60

                print(
                    f"Processed: {processed:,} | "
                    f"Pending candidates: {len(batch):,} | "
                    f"Time: {elapsed:.1f} min"
                )

        # Final batch

        if batch:

            candidate_cur.executemany(
                """
                INSERT OR IGNORE INTO candidates
                (source1_id, target_id)
                VALUES (?, ?)
                """,
                batch
            )

            candidate_con.commit()

            candidate_links += len(batch)

            batch.clear()

    elapsed = (time.time() - start) / 60

    print()
    print(
        f"Finished {processed:,} records "
        f"in {elapsed:.1f} min"
    )


# =========================================================
# WRITE FINAL OUTPUT
# =========================================================

def write_outputs(candidate_con):

    print()
    print("=" * 70)
    print("WRITING FINAL OUTPUT")
    print("=" * 70)

    start = time.time()

    # -----------------------------------------------------
    # Candidate pairs
    # -----------------------------------------------------

    print("\nWriting candidate_pairs.tsv...")

    candidate_cur = candidate_con.cursor()

    candidate_cur.execute("""
        SELECT source1_id, target_id
        FROM candidates
        ORDER BY source1_id
    """)

    with open(
        CAND_FILE,
        "w",
        encoding="utf-8",
        newline=""
    ) as f:

        writer = csv.writer(
            f,
            delimiter="\t",
            lineterminator="\n"
        )

        writer.writerow([
            "source1_entity_id",
            "candidate_entity_ids"
        ])

        current_s1 = None
        ids = []

        rows_written = 0

        for s1_id, target_id in candidate_cur:

            if current_s1 is None:
                current_s1 = s1_id

            if s1_id != current_s1:

                writer.writerow([
                    current_s1,
                    ",".join(ids)
                ])

                rows_written += 1

                current_s1 = s1_id
                ids = []

            ids.append(target_id)

        if current_s1 is not None:

            writer.writerow([
                current_s1,
                ",".join(ids)
            ])

            rows_written += 1

    print(
        f"Candidate rows written: {rows_written:,}"
    )

    # -----------------------------------------------------
    # Matching results
    # -----------------------------------------------------

    print("\nWriting matching_results.tsv...")

    candidate_cur.execute("""
        SELECT source1_id, target_id
        FROM candidates
        ORDER BY source1_id
    """)

    with open(
        MATCH_FILE,
        "w",
        encoding="utf-8",
        newline=""
    ) as f:

        writer = csv.writer(
            f,
            delimiter="\t",
            lineterminator="\n"
        )

        writer.writerow([
            "source1_entity_id",
            "matched_entity_ids"
        ])

        current_s1 = None
        ids = []

        rows_written = 0

        for s1_id, target_id in candidate_cur:

            if current_s1 is None:
                current_s1 = s1_id

            if s1_id != current_s1:

                writer.writerow([
                    current_s1,
                    ",".join(ids)
                ])

                rows_written += 1

                current_s1 = s1_id
                ids = []

            ids.append(target_id)

        if current_s1 is not None:

            writer.writerow([
                current_s1,
                ",".join(ids)
            ])

            rows_written += 1

    print(
        f"Matching rows written: {rows_written:,}"
    )

    elapsed = (time.time() - start) / 60

    print(
        f"\nOutput generation complete in "
        f"{elapsed:.1f} min"
    )


# =========================================================
# ENSURE EVERY SOURCE 1 ENTITY HAS A ROW
# =========================================================

def add_missing_source1_rows(candidate_con):

    print()
    print("=" * 70)
    print("ENSURING ALL SOURCE 1 ENTITIES ARE PRESENT")
    print("=" * 70)

    # The candidate database only contains S1 entities that
    # received at least one candidate.
    #
    # We therefore create a temporary database containing
    # all Source 1 IDs, then merge candidates.

    all_s1_db = os.path.join(
        BASE,
        "temp_s1.db"
    )

    if os.path.exists(all_s1_db):
        os.remove(all_s1_db)

    con = sqlite3.connect(all_s1_db)

    con.execute("PRAGMA journal_mode=OFF")
    con.execute("PRAGMA synchronous=OFF")
    con.execute("PRAGMA temp_store=FILE")

    con.execute("""
        CREATE TABLE s1 (
            entity_id TEXT PRIMARY KEY
        )
    """)

    con.commit()

    cur = con.cursor()

    batch = []

    count = 0

    with open(
        S1_FILE,
        "r",
        encoding="utf-8",
        errors="ignore"
    ) as f:

        reader = csv.DictReader(
            f,
            delimiter="\t"
        )

        for row in reader:

            batch.append(
                (row["entity_id"],)
            )

            if len(batch) >= BATCH_SIZE:

                cur.executemany(
                    """
                    INSERT INTO s1(entity_id)
                    VALUES (?)
                    """,
                    batch
                )

                con.commit()

                count += len(batch)

                batch.clear()

        if batch:

            cur.executemany(
                """
                INSERT INTO s1(entity_id)
                VALUES (?)
                """,
                batch
            )

            con.commit()

            count += len(batch)

    print(
        f"Loaded Source 1 IDs: {count:,}"
    )

    # -----------------------------------------------------
    # Rebuild outputs using LEFT JOIN
    # -----------------------------------------------------

    final_candidate = CAND_FILE + ".tmp"
    final_match = MATCH_FILE + ".tmp"

    print("\nRebuilding candidate output...")

    query = """
        SELECT
            s.entity_id,
            GROUP_CONCAT(c.target_id)
        FROM s1 s
        LEFT JOIN candidates c
            ON s.entity_id = c.source1_id
        GROUP BY s.entity_id
    """

    source_cur = con.cursor()

    source_cur.execute(query)

    with open(
        final_candidate,
        "w",
        encoding="utf-8",
        newline=""
    ) as f:

        writer = csv.writer(
            f,
            delimiter="\t",
            lineterminator="\n"
        )

        writer.writerow([
            "source1_entity_id",
            "candidate_entity_ids"
        ])

        for s1_id, ids in source_cur:

            writer.writerow([
                s1_id,
                ids if ids else ""
            ])

    print("\nRebuilding matching output...")

    source_cur.execute(query)

    with open(
        final_match,
        "w",
        encoding="utf-8",
        newline=""
    ) as f:

        writer = csv.writer(
            f,
            delimiter="\t",
            lineterminator="\n"
        )

        writer.writerow([
            "source1_entity_id",
            "matched_entity_ids"
        ])

        for s1_id, ids in source_cur:

            writer.writerow([
                s1_id,
                ids if ids else ""
            ])

    con.close()

    os.replace(
        final_candidate,
        CAND_FILE
    )

    os.replace(
        final_match,
        MATCH_FILE
    )

    os.remove(all_s1_db)

    print("\nAll Source 1 entities included.")


# =========================================================
# MAIN
# =========================================================

def main():

    print("=" * 70)
    print("AMAZON ML CHALLENGE 2026")
    print("MEMORY-SAFE FULL TEST BASELINE")
    print("=" * 70)

    total_start = time.time()

    # -----------------------------------------------------
    # Create source index
    # -----------------------------------------------------

    index_con = create_db()

    try:

        # Source 2

        build_index(
            index_con,
            S2_FILE
        )

        candidate_con, candidate_db = create_candidate_db()

        try:

            process_source(
                index_con,
                candidate_con,
                S2_FILE
            )

        finally:

            index_con.close()

        # -------------------------------------------------
        # Rebuild index for Source 3
        # -------------------------------------------------

        index_con = create_db()

        try:

            build_index(
                index_con,
                S3_FILE
            )

            process_source(
                index_con,
                candidate_con,
                S3_FILE
            )

        finally:

            index_con.close()

        # -------------------------------------------------
        # Final outputs
        # -------------------------------------------------

        add_missing_source1_rows(
            candidate_con
        )

        candidate_con.close()

        print()
        print("=" * 70)
        print("INFERENCE COMPLETE")
        print("=" * 70)

        print(
            f"matching_results.tsv: "
            f"{MATCH_FILE}"
        )

        print(
            f"candidate_pairs.tsv: "
            f"{CAND_FILE}"
        )

        elapsed = (time.time() - total_start) / 60

        print(
            f"\nTotal runtime: {elapsed:.1f} min"
        )

    finally:

        if os.path.exists(DB_FILE):
            os.remove(DB_FILE)

        if os.path.exists(
            os.path.join(BASE, "temp_candidates.db")
        ):
            # Keep candidate DB until after output generation
            # only if it still exists.
            pass


if __name__ == "__main__":
    main()
