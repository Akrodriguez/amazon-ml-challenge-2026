import os
import csv
import sqlite3
import hashlib
import time

# =========================================================
# PATHS
# =========================================================

BASE = os.path.expanduser("~/SageMaker/student_resource")

S1_FILE = os.path.join(BASE, "dataset/test/test_source1.tsv")
S2_FILE = os.path.join(BASE, "dataset/test/test_source2.tsv")
S3_FILE = os.path.join(BASE, "dataset/test/test_source3.tsv")

OUT_DIR = os.path.join(BASE, "output")
os.makedirs(OUT_DIR, exist_ok=True)

MATCH_FILE = os.path.join(OUT_DIR, "matching_results.tsv")
CAND_FILE = os.path.join(OUT_DIR, "candidate_pairs.tsv")

# IMPORTANT:
# /home/ec2-user/SageMaker is only 4.9 GB.
# /home/ec2-user is on the larger root filesystem.
WORK_DIR = "/home/ec2-user/amazon_ml_work"

INDEX_DB = os.path.join(WORK_DIR, "source_index.db")
CAND_DB = os.path.join(WORK_DIR, "candidates.db")

BATCH_SIZE = 100_000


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

    value = int.from_bytes(
        digest,
        "big",
        signed=False
    )

    if value >= 2**63:
        value -= 2**64

    return value


# =========================================================
# ID CONVERSION
# =========================================================

def numeric_id(entity_id):
    """
    S1-714132312 -> 714132312
    S2-192345572 -> 192345572
    S3-123456789 -> 123456789
    """
    return int(entity_id.split("-", 1)[1])


def s1_id(num):
    return "S1-" + str(num)


def target_id(num, source_type):
    """
    source_type:
        2 -> S2
        3 -> S3
    """
    return f"S{source_type}-{num}"


# =========================================================
# CLEAN OLD WORK
# =========================================================

def prepare_workdir():
    os.makedirs(WORK_DIR, exist_ok=True)

    for path in [INDEX_DB, CAND_DB]:
        if os.path.exists(path):
            print(f"Removing old temporary DB: {path}")
            os.remove(path)


# =========================================================
# CREATE INDEX DATABASE
# =========================================================

def create_index_db():
    con = sqlite3.connect(INDEX_DB)

    con.execute("PRAGMA journal_mode=OFF")
    con.execute("PRAGMA synchronous=OFF")
    con.execute("PRAGMA temp_store=FILE")
    con.execute("PRAGMA cache_size=-50000")

    con.execute("""
        CREATE TABLE source_index (
            key_type INTEGER NOT NULL,
            key_hash INTEGER NOT NULL,
            s1_num INTEGER NOT NULL
        )
    """)

    con.execute("""
        CREATE INDEX idx_source_index
        ON source_index(key_type, key_hash)
    """)

    con.commit()

    return con


# =========================================================
# CREATE COMPACT CANDIDATE DATABASE
# =========================================================

def create_candidate_db():
    con = sqlite3.connect(CAND_DB)

    con.execute("PRAGMA journal_mode=OFF")
    con.execute("PRAGMA synchronous=OFF")
    con.execute("PRAGMA temp_store=FILE")
    con.execute("PRAGMA cache_size=-50000")

    # Integer-only candidate storage.
    #
    # target_code:
    #   positive = S2
    #   negative = S3
    #
    # Example:
    #   S2-192345572 -> 192345572
    #   S3-192345572 -> -192345572
    #
    # This keeps the database much smaller than storing strings.

    con.execute("""
        CREATE TABLE candidates (
            s1_num INTEGER NOT NULL,
            target_code INTEGER NOT NULL,
            PRIMARY KEY (s1_num, target_code)
        ) WITHOUT ROWID
    """)

    con.commit()

    return con


# =========================================================
# BUILD SOURCE INDEX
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

        reader = csv.DictReader(
            f,
            delimiter="\t"
        )

        for row in reader:

            entity_num = numeric_id(
                row["entity_id"]
            )

            name = normalize(
                row.get("business_name", "")
            )

            address = normalize(
                row.get("business_address", "")
            )

            if name:
                batch.append(
                    (
                        1,
                        hash_key(name),
                        entity_num
                    )
                )

            if address:
                batch.append(
                    (
                        2,
                        hash_key(address),
                        entity_num
                    )
                )

            rows += 1

            if len(batch) >= BATCH_SIZE:

                cur.executemany(
                    """
                    INSERT INTO source_index
                    (key_type, key_hash, s1_num)
                    VALUES (?, ?, ?)
                    """,
                    batch
                )

                con.commit()

                keys += len(batch)
                batch.clear()

                if rows % 500_000 == 0:
                    elapsed = (
                        time.time() - start
                    ) / 60

                    print(
                        f"Rows: {rows:,} | "
                        f"Keys: {keys:,} | "
                        f"Time: {elapsed:.1f} min"
                    )

        if batch:

            cur.executemany(
                """
                INSERT INTO source_index
                (key_type, key_hash, s1_num)
                VALUES (?, ?, ?)
                """,
                batch
            )

            con.commit()

            keys += len(batch)

    elapsed = (time.time() - start) / 60

    print(
        f"\nIndex complete: "
        f"{rows:,} rows, "
        f"{keys:,} keys, "
        f"{elapsed:.1f} min"
    )


# =========================================================
# PROCESS SOURCE
# =========================================================

def process_source(
    index_con,
    candidate_con,
    source_file,
    source_type
):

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
    inserted = 0

    for_update = []

    with open(
        source_file,
        "r",
        encoding="utf-8",
        errors="ignore"
    ) as f:

        reader = csv.DictReader(
            f,
            delimiter="\t"
        )

        for row in reader:

            target_num = numeric_id(
                row["entity_id"]
            )

            if source_type == 2:
                target_code = target_num
            else:
                target_code = -target_num

            name = normalize(
                row.get("business_name", "")
            )

            address = normalize(
                row.get("business_address", "")
            )

            # -------------------------------------------------
            # NAME BLOCK
            # -------------------------------------------------

            if name:

                h = hash_key(name)

                index_cur.execute(
                    """
                    SELECT s1_num
                    FROM source_index
                    WHERE key_type = 1
                      AND key_hash = ?
                    """,
                    (h,)
                )

                for result in index_cur:

                    batch.append(
                        (
                            result[0],
                            target_code
                        )
                    )

            # -------------------------------------------------
            # ADDRESS BLOCK
            # -------------------------------------------------

            if address:

                h = hash_key(address)

                index_cur.execute(
                    """
                    SELECT s1_num
                    FROM source_index
                    WHERE key_type = 2
                      AND key_hash = ?
                    """,
                    (h,)
                )

                for result in index_cur:

                    batch.append(
                        (
                            result[0],
                            target_code
                        )
                    )

            # -------------------------------------------------
            # WRITE BATCH
            # -------------------------------------------------

            if len(batch) >= BATCH_SIZE:

                candidate_cur.executemany(
                    """
                    INSERT OR IGNORE INTO candidates
                    (s1_num, target_code)
                    VALUES (?, ?)
                    """,
                    batch
                )

                candidate_con.commit()

                inserted += len(batch)

                batch.clear()

            processed += 1

            if processed % 500_000 == 0:

                elapsed = (
                    time.time() - start
                ) / 60

                print(
                    f"Processed: {processed:,} | "
                    f"Pending: {len(batch):,} | "
                    f"Time: {elapsed:.1f} min"
                )

        # Final batch

        if batch:

            candidate_cur.executemany(
                """
                INSERT OR IGNORE INTO candidates
                (s1_num, target_code)
                VALUES (?, ?)
                """,
                batch
            )

            candidate_con.commit()

            inserted += len(batch)

            batch.clear()

    elapsed = (time.time() - start) / 60

    print(
        f"\nFinished {processed:,} records "
        f"in {elapsed:.1f} min"
    )

    print(
        f"Candidate insert attempts: "
        f"{inserted:,}"
    )


# =========================================================
# WRITE OUTPUTS
# =========================================================

def write_outputs(candidate_con):

    print()
    print("=" * 70)
    print("WRITING OUTPUT FILES")
    print("=" * 70)

    start = time.time()

    cur = candidate_con.cursor()

    query = """
        SELECT s1_num, target_code
        FROM candidates
        ORDER BY s1_num
    """

    # -----------------------------------------------------
    # Candidate output
    # -----------------------------------------------------

    print("\nWriting candidate_pairs.tsv...")

    cur.execute(query)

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

        for s1_num_value, target_code in cur:

            if current_s1 is None:
                current_s1 = s1_num_value

            if s1_num_value != current_s1:

                writer.writerow([
                    s1_id(current_s1),
                    ",".join(ids)
                ])

                current_s1 = s1_num_value
                ids = []

            if target_code > 0:
                ids.append(
                    target_id(target_code, 2)
                )
            else:
                ids.append(
                    target_id(-target_code, 3)
                )

        if current_s1 is not None:

            writer.writerow([
                s1_id(current_s1),
                ",".join(ids)
            ])

    # -----------------------------------------------------
    # Matching output
    #
    # For Phase 1, every candidate is accepted.
    # -----------------------------------------------------

    print("\nWriting matching_results.tsv...")

    cur.execute(query)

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

        for s1_num_value, target_code in cur:

            if current_s1 is None:
                current_s1 = s1_num_value

            if s1_num_value != current_s1:

                writer.writerow([
                    s1_id(current_s1),
                    ",".join(ids)
                ])

                current_s1 = s1_num_value
                ids = []

            if target_code > 0:
                ids.append(
                    target_id(target_code, 2)
                )
            else:
                ids.append(
                    target_id(-target_code, 3)
                )

        if current_s1 is not None:

            writer.writerow([
                s1_id(current_s1),
                ",".join(ids)
            ])

    elapsed = (time.time() - start) / 60

    print(
        f"\nOutput generation complete "
        f"in {elapsed:.1f} min"
    )


# =========================================================
# ADD MISSING S1 ROWS
# =========================================================

def ensure_all_source1(candidate_con):

    print()
    print("=" * 70)
    print("ENSURING ALL SOURCE 1 ENTITIES ARE PRESENT")
    print("=" * 70)

    # Existing output files only contain S1 entities that
    # received candidates.
    #
    # We rebuild both outputs by streaming Source 1 and
    # querying candidates one S1 at a time.

    temp_candidate = CAND_FILE + ".tmp"
    temp_match = MATCH_FILE + ".tmp"

    cur = candidate_con.cursor()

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

        with open(
            temp_candidate,
            "w",
            encoding="utf-8",
            newline=""
        ) as cf, open(
            temp_match,
            "w",
            encoding="utf-8",
            newline=""
        ) as mf:

            candidate_writer = csv.writer(
                cf,
                delimiter="\t",
                lineterminator="\n"
            )

            match_writer = csv.writer(
                mf,
                delimiter="\t",
                lineterminator="\n"
            )

            candidate_writer.writerow([
                "source1_entity_id",
                "candidate_entity_ids"
            ])

            match_writer.writerow([
                "source1_entity_id",
                "matched_entity_ids"
            ])

            count = 0
            with_candidates = 0

            for row in reader:

                entity_id = row["entity_id"]
                num = numeric_id(entity_id)

                cur.execute(
                    """
                    SELECT target_code
                    FROM candidates
                    WHERE s1_num = ?
                    """,
                    (num,)
                )

                ids = []

                for result in cur:

                    code = result[0]

                    if code > 0:
                        ids.append(
                            target_id(code, 2)
                        )
                    else:
                        ids.append(
                            target_id(-code, 3)
                        )

                if ids:
                    with_candidates += 1

                value = ",".join(ids)

                candidate_writer.writerow([
                    entity_id,
                    value
                ])

                match_writer.writerow([
                    entity_id,
                    value
                ])

                count += 1

                if count % 500_000 == 0:

                    print(
                        f"Source 1 processed: "
                        f"{count:,} | "
                        f"with candidates: "
                        f"{with_candidates:,}"
                    )

    os.replace(
        temp_candidate,
        CAND_FILE
    )

    os.replace(
        temp_match,
        MATCH_FILE
    )

    print(
        f"\nSource 1 rows written: {count:,}"
    )

    print(
        f"Source 1 with candidates: "
        f"{with_candidates:,}"
    )


# =========================================================
# MAIN
# =========================================================

def main():

    print("=" * 70)
    print("AMAZON ML CHALLENGE 2026")
    print("COMPACT DISK-BACKED FULL BASELINE")
    print("=" * 70)

    total_start = time.time()

    prepare_workdir()

    # -----------------------------------------------------
    # Candidate database
    # -----------------------------------------------------

    candidate_con = create_candidate_db()

    try:

        # =================================================
        # SOURCE 2
        # =================================================

        index_con = create_index_db()

        try:

            build_index(
                index_con,
                S2_FILE
            )

            process_source(
                index_con,
                candidate_con,
                S2_FILE,
                2
            )

        finally:

            index_con.close()

            if os.path.exists(INDEX_DB):
                os.remove(INDEX_DB)

        # =================================================
        # SOURCE 3
        # =================================================

        index_con = create_index_db()

        try:

            build_index(
                index_con,
                S3_FILE
            )

            process_source(
                index_con,
                candidate_con,
                S3_FILE,
                3
            )

        finally:

            index_con.close()

            if os.path.exists(INDEX_DB):
                os.remove(INDEX_DB)

        # =================================================
        # OUTPUTS
        # =================================================

        ensure_all_source1(
            candidate_con
        )

        print()
        print("=" * 70)
        print("FULL INFERENCE COMPLETE")
        print("=" * 70)

        print(
            f"Matching: {MATCH_FILE}"
        )

        print(
            f"Candidates: {CAND_FILE}"
        )

        elapsed = (
            time.time() - total_start
        ) / 60

        print(
            f"Total runtime: {elapsed:.1f} min"
        )

    finally:

        candidate_con.close()

        # Candidate DB is temporary and can be deleted
        # after final TSVs have been produced.
        if os.path.exists(CAND_DB):
            print(
                f"\nRemoving temporary candidate DB:"
                f" {CAND_DB}"
            )
            os.remove(CAND_DB)


if __name__ == "__main__":
    main()
