#!/usr/bin/env python3
"""Fast, disk-backed blocking audit for Amazon ML Challenge 2026.

This program measures *link recall* of several deterministic blocking keys using
the training ground truth.  It does not create candidates and deliberately does
not train a matcher.  That separation is important: a classifier cannot recover
a true pair that a blocking stage never generated.

It is designed for the full challenge data on a small SageMaker instance.  TSVs
are streamed into SQLite; no pandas DataFrame or Python ``iloc`` loop over all
Source-1 records is used.

Example (run from student_resource):
    python3 audit_blocking.py --base . --work-dir /home/ec2-user/amazon_ml_work

The output includes the exact recall ceiling for each key and their union.  Use
those measured results to decide which keys are safe to carry into candidate
generation; do not infer blocking quality from the number of unique names.
"""

from __future__ import annotations

import argparse
import csv
import os
import re
import sqlite3
import time
import unicodedata
from pathlib import Path


LEGAL_SUFFIXES = {
    "inc", "incorporated", "corp", "corporation", "co", "company",
    "llc", "llp", "ltd", "limited", "plc", "pvt", "private", "public",
    "llc", "gmbh", "sa", "sas", "sarl", "bv", "ag", "pte", "pty",
    "lp", "pc", "llp", "lllp", "llc", "holdings",
}

TOKEN_REPLACEMENTS = {
    # Legal/name variants.  The core-name key strips legal suffixes afterwards.
    "incorporated": "inc", "corporation": "corp", "companies": "company",
    "limited": "ltd", "private": "pvt", "pvt.": "pvt",
    # Address variants.  Keep the canonical abbreviations short and consistent.
    "street": "st", "st.": "st", "road": "rd", "rd.": "rd",
    "avenue": "ave", "ave.": "ave", "boulevard": "blvd", "blvd.": "blvd",
    "lane": "ln", "ln.": "ln", "drive": "dr", "dr.": "dr",
    "highway": "hwy", "hwy.": "hwy", "parkway": "pkwy",
    "building": "bldg", "bldg.": "bldg", "floor": "fl",
    "apartment": "apt", "suite": "ste", "near": "nr",
    "and": "and", "&": "and",
}


def normalize(value: object) -> str:
    """Produce a conservative Unicode-aware, whitespace-normalised token string."""
    if value is None:
        return ""
    text = unicodedata.normalize("NFKC", str(value)).casefold().strip()
    if not text or text in {"nan", "none", "null"}:
        return ""
    text = text.replace("&", " and ")
    # Hyphenated words should still match their space-separated form.  Preserve
    # digits and Unicode letters; they carry useful address information.
    text = re.sub(r"[^\w\s]", " ", text, flags=re.UNICODE)
    tokens = [TOKEN_REPLACEMENTS.get(token, token) for token in text.split()]
    return " ".join(tokens)


def name_core(name: str) -> str:
    """Remove only legal/business-form suffixes, never descriptive name tokens."""
    return " ".join(token for token in name.split() if token not in LEGAL_SUFFIXES)


def sorted_tokens(value: str) -> str:
    """A word-order-invariant variant.  Repeated tokens are kept intentionally."""
    return " ".join(sorted(value.split()))


def address_without_unit(address: str) -> str:
    """Remove a unit designator and its immediately following identifier.

    This is deliberately narrow: it helps ``Suite 4``/missing-suite noise without
    removing street numbers, city names, PIN codes, or landmark information.
    """
    tokens = address.split()
    kept: list[str] = []
    skip_next = False
    for token in tokens:
        if skip_next:
            skip_next = False
            continue
        if token in {"apt", "apartment", "suite", "ste", "unit", "fl", "floor"}:
            skip_next = True
            continue
        kept.append(token)
    return " ".join(kept)


def feature_values(row: dict[str, str]) -> tuple[str, str, str, str, str, str, str]:
    country = normalize(row.get("country", ""))
    name = normalize(row.get("business_name", ""))
    core = name_core(name)
    name_sorted = sorted_tokens(core)
    address = normalize(row.get("business_address", ""))
    address_unitless = address_without_unit(address)
    address_sorted = sorted_tokens(address_unitless)
    return country, name, core, name_sorted, address, address_unitless, address_sorted


def configure(connection: sqlite3.Connection) -> None:
    connection.execute("PRAGMA journal_mode=OFF")
    connection.execute("PRAGMA synchronous=OFF")
    connection.execute("PRAGMA temp_store=FILE")
    connection.execute("PRAGMA cache_size=-250000")
    connection.execute("PRAGMA locking_mode=EXCLUSIVE")


def create_schema(connection: sqlite3.Connection) -> None:
    connection.executescript(
        """
        CREATE TABLE s1 (
            entity_id TEXT PRIMARY KEY,
            country TEXT NOT NULL,
            name TEXT NOT NULL,
            name_core TEXT NOT NULL,
            name_sorted TEXT NOT NULL,
            address TEXT NOT NULL,
            address_unitless TEXT NOT NULL,
            address_sorted TEXT NOT NULL
        ) WITHOUT ROWID;

        CREATE TABLE target (
            entity_id TEXT PRIMARY KEY,
            country TEXT NOT NULL,
            name TEXT NOT NULL,
            name_core TEXT NOT NULL,
            name_sorted TEXT NOT NULL,
            address TEXT NOT NULL,
            address_unitless TEXT NOT NULL,
            address_sorted TEXT NOT NULL
        ) WITHOUT ROWID;

        CREATE TABLE truth (
            source1_entity_id TEXT NOT NULL,
            target_entity_id TEXT NOT NULL,
            PRIMARY KEY (source1_entity_id, target_entity_id)
        ) WITHOUT ROWID;
        """
    )


def load_source(connection: sqlite3.Connection, path: Path, table: str) -> int:
    start = time.time()
    batch: list[tuple[str, str, str, str, str, str, str, str]] = []
    count = 0
    insert_sql = f"INSERT INTO {table} VALUES (?, ?, ?, ?, ?, ?, ?, ?)"
    with path.open("r", encoding="utf-8", errors="replace", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        required = {"entity_id", "business_name", "business_address", "country"}
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise ValueError(f"{path} is not a valid source TSV; expected columns {sorted(required)}")
        for row in reader:
            batch.append((row["entity_id"], *feature_values(row)))
            count += 1
            if len(batch) >= 100_000:
                connection.executemany(insert_sql, batch)
                connection.commit()
                batch.clear()
            if count % 500_000 == 0:
                elapsed = (time.time() - start) / 60
                print(f"  {table}: {count:,} rows loaded ({elapsed:.1f} min)", flush=True)
    if batch:
        connection.executemany(insert_sql, batch)
        connection.commit()
    print(f"  {table}: {count:,} rows loaded ({(time.time() - start) / 60:.1f} min)", flush=True)
    return count


def load_truth(connection: sqlite3.Connection, path: Path) -> tuple[int, int, int]:
    """Load the exploded true links and report all/singleton ground-truth rows."""
    start = time.time()
    batch: list[tuple[str, str]] = []
    entities = links = singleton_rows = 0
    with path.open("r", encoding="utf-8", errors="replace", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        required = {"source1_entity_id", "matched_entity_ids"}
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise ValueError(f"{path} is not a valid ground-truth TSV")
        for row in reader:
            entities += 1
            source = row["source1_entity_id"]
            raw_targets = (row.get("matched_entity_ids") or "").strip()
            targets = [target.strip() for target in raw_targets.split(",") if target.strip()]
            if not targets:
                singleton_rows += 1
            for target in targets:
                batch.append((source, target))
                links += 1
            if len(batch) >= 100_000:
                connection.executemany("INSERT OR IGNORE INTO truth VALUES (?, ?)", batch)
                connection.commit()
                batch.clear()
            if entities % 500_000 == 0:
                print(f"  truth: {entities:,} S1 rows, {links:,} links loaded", flush=True)
    if batch:
        connection.executemany("INSERT OR IGNORE INTO truth VALUES (?, ?)", batch)
        connection.commit()
    print(f"  truth: {entities:,} S1 rows, {links:,} links loaded ({(time.time() - start) / 60:.1f} min)", flush=True)
    return entities, links, singleton_rows


def run_audit(connection: sqlite3.Connection) -> None:
    """Evaluate strict-country blocking keys against every labelled link."""
    print("\nMeasuring recall ceiling with SQLite joins. This is the only slow query.", flush=True)
    start = time.time()
    # All candidate keys below include country.  This prevents enormous, unsafe
    # cross-country blocks while retaining France as an open string label.
    country_same = "s.country = t.country AND s.country <> ''"
    key_tests = {
        "exact normalised name": "s.name <> '' AND s.name = t.name",
        "legal-suffix-free name": "s.name_core <> '' AND s.name_core = t.name_core",
        "word-order-free core name": "s.name_sorted <> '' AND s.name_sorted = t.name_sorted",
        "exact normalised address": "s.address <> '' AND s.address = t.address",
        "address without unit": "s.address_unitless <> '' AND s.address_unitless = t.address_unitless",
        "word-order-free address": "s.address_sorted <> '' AND s.address_sorted = t.address_sorted",
    }
    aliases = list(key_tests)
    select_terms = ["COUNT(*) AS total_links", f"SUM(CASE WHEN {country_same} THEN 1 ELSE 0 END) AS same_country"]
    for index, expression in enumerate(key_tests.values()):
        select_terms.append(
            f"SUM(CASE WHEN {country_same} AND ({expression}) THEN 1 ELSE 0 END) AS k{index}"
        )
    union = " OR ".join(f"({expression})" for expression in key_tests.values())
    select_terms.append(
        f"SUM(CASE WHEN {country_same} AND ({union}) THEN 1 ELSE 0 END) AS union_links"
    )
    query = f"""
        SELECT {', '.join(select_terms)}
        FROM truth g
        JOIN s1 s ON s.entity_id = g.source1_entity_id
        JOIN target t ON t.entity_id = g.target_entity_id
    """
    row = connection.execute(query).fetchone()
    if row is None or not row[0]:
        raise RuntimeError("No labelled links joined to both source tables. Check paths and IDs.")
    total = row[0]
    print(f"\nLabelled links joined: {total:,}")
    print(f"Country agreement:       {row[1]:,} ({row[1] / total:.2%})")
    print("\nStrict-country blocking-key link recall:")
    for index, label in enumerate(aliases):
        captured = row[2 + index] or 0
        print(f"  {label:<31} {captured:>10,} / {total:,}  ({captured / total:.2%})")
    union_links = row[-1] or 0
    print(f"  {'UNION of all six keys':<31} {union_links:>10,} / {total:,}  ({union_links / total:.2%})")

    # Grouping is performed by SQLite; Python only sees one aggregate per Source-1
    # record.  It measures whether a whole entity's link set is fully retrievable.
    entity_query = f"""
        SELECT
            g.source1_entity_id,
            COUNT(*) AS true_links,
            SUM(CASE WHEN {country_same} AND ({union}) THEN 1 ELSE 0 END) AS captured_links
        FROM truth g
        JOIN s1 s ON s.entity_id = g.source1_entity_id
        JOIN target t ON t.entity_id = g.target_entity_id
        GROUP BY g.source1_entity_id
    """
    linked_entities = all_captured = any_captured = 0
    for _, true_links, captured_links in connection.execute(entity_query):
        linked_entities += 1
        if captured_links:
            any_captured += 1
        if captured_links == true_links:
            all_captured += 1
    print("\nPer-entity coverage (linked Source-1 entities only):")
    print(f"  at least one true link generated: {any_captured:,} / {linked_entities:,} ({any_captured / linked_entities:.2%})")
    print(f"  every true link generated:        {all_captured:,} / {linked_entities:,} ({all_captured / linked_entities:.2%})")
    print(f"\nAudit query runtime: {(time.time() - start) / 60:.1f} min")


def main() -> int:
    parser = argparse.ArgumentParser(description="Measure training blocking recall without loading the full data into RAM.")
    parser.add_argument("--base", default=".", help="Directory containing dataset/train (default: current directory)")
    parser.add_argument("--work-dir", default="/home/ec2-user/amazon_ml_work", help="Directory for the temporary SQLite database")
    parser.add_argument("--keep-db", action="store_true", help="Keep the SQLite database after the audit for debugging")
    args = parser.parse_args()

    base = Path(args.base).expanduser().resolve()
    train = base / "dataset" / "train"
    paths = {
        "s1": train / "train_source1.tsv",
        "s2": train / "train_source2.tsv",
        "s3": train / "train_source3.tsv",
        "truth": train / "train_ground_truth.tsv",
    }
    missing = [str(path) for path in paths.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing required training file(s):\n  " + "\n  ".join(missing))

    work_dir = Path(args.work_dir).expanduser()
    work_dir.mkdir(parents=True, exist_ok=True)
    db_path = work_dir / "blocking_audit.sqlite"
    if db_path.exists():
        db_path.unlink()

    print("Amazon ML Challenge 2026 — blocking recall audit")
    print(f"Dataset: {train}")
    print(f"Temporary database: {db_path}")
    started = time.time()
    connection = sqlite3.connect(str(db_path))
    try:
        configure(connection)
        create_schema(connection)
        print("\nStreaming and normalising source files:")
        load_source(connection, paths["s1"], "s1")
        load_source(connection, paths["s2"], "target")
        load_source(connection, paths["s3"], "target")
        print("\nStreaming labelled links:")
        all_s1, links, singletons = load_truth(connection, paths["truth"])
        print(f"\nGround truth: {all_s1:,} S1 rows; {links:,} links; {singletons:,} singleton rows")
        run_audit(connection)
        print(f"\nCompleted in {(time.time() - started) / 60:.1f} min")
        return 0
    finally:
        connection.close()
        if not args.keep_db and db_path.exists():
            db_path.unlink()


if __name__ == "__main__":
    raise SystemExit(main())
