"""
Step 3: Bronze load.

Reads the vendor's pipe-delimited files exactly as delivered and writes them to
Delta tables, typed by the schema contracts in schemas/*.yaml:
    landing zips  ->  bronze.staging (extracted .txt)  ->  bronze.orig_raw / bronze.perf_raw

Design decisions (defensible in interview):
  - The manifest is the gatekeeper: only files recorded in ops.manifest are loaded.
  - Extracted .txt files go to a separate staging Volume, never into landing,
    because landing holds untouched vendor files only. Staging is disposable.
  - The contract is enforced on read: column count checked first, then Spark
    reads with explicit types in FAILFAST mode, so a value that doesn't fit its
    type stops the load instead of silently becoming null.
  - Bronze keeps the data as delivered: sentinels (999, 9999, XX) and yyyyMM
    strings are NOT cleaned here. That is silver's job (ELT).
  - Loads are idempotent: each (release, vintage) slice is replaced atomically
    with Delta replaceWhere, so a re-run never duplicates rows.
  - One table per file type with all vintages stacked, not a table per vintage.
"""

import argparse                                   # Read job parameters instead of hardcoding them.
import os                                         # File paths and sizes on the Volume.
import uuid                                       # Unique ID per load run, for lineage.
import zipfile                                    # Extract the .txt files Spark can't read inside a zip.
from datetime import datetime, timezone           # UTC load timestamp.

import yaml                                       # Read the schema contracts (pyyaml, installed by the job environment).
from pyspark.sql import SparkSession, functions as F   # Spark session, plus column functions (lit, col, sum...).
from pyspark.sql.types import (                   # Spark types the YAML types map onto.
    StructType, StructField, StringType, IntegerType, DecimalType,
)

FILE_TYPES = ["orig", "perf"]                     # Load origination first: it's the parent table (one row per loan).


def parse_args():
    """Read parameters passed in by the Databricks job."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--release-id", required=True)        # Which release to load: never guessed.
    parser.add_argument("--schemas-dir", required=True)       # Where the YAML contracts were deployed.
    parser.add_argument("--catalog", default="workspace")
    parser.add_argument("--vintages", default="")             # e.g. "2007" or "2005,2006"; empty = all manifested.
    parser.add_argument("--job-run-id", default=None)         # Filled in by the job, for lineage.
    return parser.parse_args()


def spark_type(yaml_type):
    """Translate a contract type ('int', 'string', 'decimal(12,2)') into a Spark type."""
    if yaml_type == "string":
        return StringType()
    if yaml_type == "int":
        return IntegerType()
    if yaml_type.startswith("decimal("):                      # e.g. 'decimal(12,2)'
        precision, scale = yaml_type[8:-1].split(",")         # Strip 'decimal(' and ')', split '12,2'.
        return DecimalType(int(precision), int(scale))        # Exact decimals: no floating-point rounding on money.
    raise ValueError(f"Unknown contract type: {yaml_type}")   # Fail on anything the contract didn't define.


def load_contract(schemas_dir, file_type):
    """Read a YAML contract and build the Spark schema from it."""
    with open(os.path.join(schemas_dir, f"{file_type}.yaml")) as handle:
        contract = yaml.safe_load(handle)                     # safe_load: never executes code hidden in YAML.
    allowed_keys = {"pos", "name", "type", "nullable", "format", "pattern"}  # Every key a column entry may have.
    for c in contract["columns"]:                             # Catch malformed YAML before it becomes a cryptic error:
        stray = set(c) - allowed_keys                         # e.g. an unquoted decimal(12,2) splits into two keys.
        if stray:
            raise ValueError(f"{file_type}.yaml column {c.get('name')}: unexpected keys {stray}. Quote the type?")
    columns = sorted(contract["columns"], key=lambda c: c["pos"])  # Order by file position, whatever the YAML order.
    schema = StructType([
        StructField(c["name"], spark_type(c["type"]), True)   # Spark can't enforce NOT NULL on read, so nullability
        for c in columns                                      # is checked explicitly after loading (see below).
    ])
    required = [c["name"] for c in columns if not c["nullable"]]   # Columns the contract says can never be blank.
    return contract, schema, required


def extract_member(zip_path, member, staging_dir):
    """Extract one .txt from a zip into staging, unless an identical-size copy is already there."""
    target = os.path.join(staging_dir, member)
    with zipfile.ZipFile(zip_path) as archive:
        expected_size = archive.getinfo(member).file_size     # Uncompressed size recorded in the zip itself.
        if os.path.exists(target) and os.path.getsize(target) == expected_size:
            return target                                     # Already extracted: skipping makes re-runs cheap.
        os.makedirs(staging_dir, exist_ok=True)               # Create the staging folder on first use.
        archive.extract(member, staging_dir)                  # Streams to disk; never holds the whole file in memory.
    if os.path.getsize(target) != expected_size:              # Belt and braces: did extraction complete?
        raise IOError(f"Extraction of {member} is incomplete")
    return target


def check_column_count(path, expected, delimiter):
    """Fail fast if the file's first row doesn't have the contracted number of fields."""
    with open(path, "r") as handle:
        first_line = handle.readline().rstrip("\n")           # One line only: cheap even on a 300 MB file.
    found = len(first_line.split(delimiter))                  # Fields = delimiters + 1 (blank fields still count).
    if found != expected:
        raise ValueError(f"{os.path.basename(path)}: {found} columns, contract expects {expected}. "
                         "The vendor layout may have changed: update the contract before loading.")


def main():
    args = parse_args()
    spark = SparkSession.builder.getOrCreate()
    load_id = str(uuid.uuid4())                               # One ID for every row written by this run.
    loaded_at = datetime.now(timezone.utc)

    # The manifest decides what gets loaded: only recorded files, only this release.
    manifest = (
        spark.table(f"{args.catalog}.ops.manifest")
        .where(F.col("release_id") == args.release_id)
        .select("file_path", "vintage")
        .collect()
    )
    wanted = {int(v) for v in args.vintages.split(",") if v.strip()}   # Optional vintage filter, e.g. {2007}.
    files = sorted((r.vintage, r.file_path) for r in manifest if not wanted or r.vintage in wanted)
    if not files:                                             # Nothing manifested (or a typo in --vintages)?
        raise RuntimeError(f"No manifested files for release {args.release_id} vintages {wanted or 'all'}")

    for file_type in FILE_TYPES:
        contract, schema, required = load_contract(args.schemas_dir, file_type)
        table = f"{args.catalog}.bronze.{file_type}_raw"     # bronze.orig_raw / bronze.perf_raw

        for vintage, zip_path in files:
            member = f"sample_{file_type}_{vintage}.txt"      # Inner file name, confirmed by the manifest step.
            staging_dir = f"/Volumes/{args.catalog}/bronze/staging/{args.release_id}/{vintage}"
            txt_path = extract_member(zip_path, member, staging_dir)
            check_column_count(txt_path, contract["expected_columns"], contract["delimiter"])

            df = (
                spark.read
                .schema(schema)                               # Explicit types from the contract: no guessing.
                .option("sep", contract["delimiter"])         # Pipe-delimited.
                .option("header", "false")                    # No header row (guide p.4).
                .option("mode", "FAILFAST")                   # A value that doesn't fit its type stops the load.
                .csv(txt_path)
                .withColumn("source_file", F.col("_metadata.file_path"))   # Lineage: exact file each row came from.
                .withColumn("release_id", F.lit(args.release_id))
                .withColumn("vintage", F.lit(vintage))
                .withColumn("load_id", F.lit(load_id))
                .withColumn("loaded_at", F.lit(loaded_at))
                .withColumn("job_run_id", F.lit(args.job_run_id).cast("string"))
            )

            # Write the slice. The write parses every column, so FAILFAST is triggered here if any value is bad,
            # and because a Delta write is atomic, a failure leaves the table exactly as it was.
            slice_filter = f"release_id = '{args.release_id}' AND vintage = {vintage}"
            if spark.catalog.tableExists(table):
                df.write.format("delta").mode("overwrite").option("replaceWhere", slice_filter).saveAsTable(table)
            else:                                             # First load creates the table.
                df.write.format("delta").mode("append").saveAsTable(table)
                spark.sql(f"COMMENT ON TABLE {table} IS 'Freddie Mac {file_type} file as delivered, typed by "
                          f"schemas/{file_type}.yaml. Sentinels not cleaned. One row per source line.'")

            # Check the slice just written: row count, plus the contract's NOT NULL columns.
            written = spark.table(table).where(slice_filter)
            stats = written.agg(
                F.count(F.lit(1)).alias("rows"),
                *[F.sum(F.col(c).isNull().cast("int")).alias(c) for c in required],
            ).first()
            null_violations = {c: stats[c] for c in required if stats[c]}
            print(f"{table} vintage {vintage}: {stats['rows']:,} rows")
            if null_violations:                               # Contract broken: stop before anything builds on it.
                raise ValueError(f"{table} vintage {vintage}: nulls in NOT NULL columns {null_violations}")

    print(f"Bronze load complete: release {args.release_id}, load_id {load_id}")


if __name__ == "__main__":
    main()