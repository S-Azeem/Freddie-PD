"""
Step 1b: Landing manifest.

Records every vendor file that has landed in the Volume for a given release:
name, vintage, size, SHA-256 checksum, the files inside each zip, and when it
landed. Writes one row per file to workspace.ops.manifest.

Design decisions (defensible in interview):
  - The manifest records ARRIVAL only. It does not read or count data rows;
    that is the bronze loader's job. Keeping it cheap means it can always run.
  - Landed files are immutable. Same name + same checksum = already recorded,
    skip. Same name + DIFFERENT checksum = something changed a raw file, which
    must never happen, so the job FAILS loudly instead of silently continuing.
  - Unexpected files (not sample_YYYY.zip) are reported but not recorded, so
    noise in the folder never blocks the pipeline but is never hidden either.
"""

import argparse                      # Read command-line parameters, so release_id isn't hardcoded.
import hashlib                       # Standard library SHA-256: no extra dependency to install.
import os                            # File sizes and modification times from the filesystem.
import re                            # Regex to accept only the vendor's exact file-name pattern.
import uuid                          # Unique ID per run, so every manifest row traces to one run.
import zipfile                       # Read a zip's table of contents without extracting it.
from datetime import datetime, timezone  # Timestamps in UTC so they're unambiguous across time zones.

from pyspark.sql import SparkSession     # Spark writes the Delta table; on Databricks it's already running.
from pyspark.sql.types import (          # Explicit schema types: the manifest table has a fixed contract too.
    StructType, StructField, StringType, IntegerType, LongType, TimestampType, ArrayType,
)

# Only files named exactly like the vendor's samples are manifested; group 1 captures the vintage year.
FILE_PATTERN = re.compile(r"^sample_(\d{4})\.zip$")

# Read files in 8 MB chunks: hashing a 70 MB zip this way uses little memory, whatever the file size.
CHUNK_BYTES = 8 * 1024 * 1024

# The manifest table's schema, defined explicitly so Spark never has to guess types.
MANIFEST_SCHEMA = StructType([
    StructField("release_id", StringType(), False),          # Which vendor release, e.g. 2026Q2.
    StructField("file_name", StringType(), False),           # e.g. sample_2007.zip.
    StructField("file_path", StringType(), False),           # Full Volume path, so any row leads to the file.
    StructField("vintage", IntegerType(), False),            # Origination year parsed from the name.
    StructField("size_bytes", LongType(), False),            # Long, not int: file sizes can exceed 2 GB.
    StructField("sha256", StringType(), False),              # Fingerprint: changes if a single byte changes.
    StructField("zip_members", ArrayType(StringType()), False),  # Files inside the zip, e.g. orig + perf txt.
    StructField("uncompressed_bytes", LongType(), False),    # Total unzipped size: an early size sanity check.
    StructField("landed_at", TimestampType(), False),        # When the file arrived in the Volume.
    StructField("manifested_at", TimestampType(), False),    # When this job recorded it.
    StructField("manifest_run_id", StringType(), False),     # Unique ID of this run.
    StructField("job_run_id", StringType(), True),           # Databricks job run ID; null if run by hand.
])


def parse_args():
    """Read parameters passed in by the Databricks job."""
    parser = argparse.ArgumentParser()                       # Standard way to read --name value parameters.
    parser.add_argument("--release-id", required=True)       # Required: never guess which release to manifest.
    parser.add_argument("--catalog", default="workspace")    # Default matches our workspace; overridable.
    parser.add_argument("--job-run-id", default=None)        # Optional: filled in by the job for lineage.
    return parser.parse_args()                               # Returns an object with the values as attributes.


def sha256_of(path):
    """Compute a file's SHA-256 by streaming it in chunks."""
    digest = hashlib.sha256()                                # Start an empty hash.
    with open(path, "rb") as handle:                         # Binary mode: hash the exact bytes, no text decoding.
        for chunk in iter(lambda: handle.read(CHUNK_BYTES), b""):  # Read chunk by chunk until the file ends.
            digest.update(chunk)                             # Feed each chunk into the hash.
    return digest.hexdigest()                                # 64-character hex string, easy to store and compare.


def describe_zip(path, vintage):
    """List the files inside a zip and check the two expected data files are there."""
    with zipfile.ZipFile(path) as archive:                   # Opens only the zip's directory; nothing is extracted.
        members = archive.infolist()                         # One entry per file inside the zip.
    names = sorted(m.filename for m in members)              # Sorted so the stored list is stable between runs.
    total = sum(m.file_size for m in members)                # Uncompressed size, read from the zip's directory.
    expected = {f"sample_orig_{vintage}.txt", f"sample_perf_{vintage}.txt"}  # The guide says each zip has these two.
    missing = expected - set(names)                          # Anything expected but absent?
    if missing:                                              # A zip without its data files is unusable...
        raise ValueError(f"{os.path.basename(path)} is missing {sorted(missing)}")  # ...so stop, don't load half a vintage.
    return names, total                                      # Returned to be stored in the manifest row.


def main():
    args = parse_args()                                      # Read the job's parameters.
    spark = SparkSession.builder.getOrCreate()               # Attach to Databricks' Spark session.

    landing_dir = f"/Volumes/{args.catalog}/landing/files/{args.release_id}/zips"  # Where Step 1a put the zips.
    table = f"{args.catalog}.ops.manifest"                   # Fully qualified name: catalog.schema.table.
    run_id = str(uuid.uuid4())                               # One ID shared by every row this run writes.
    now = datetime.now(timezone.utc)                         # One timestamp for the whole run, in UTC.

    if not os.path.isdir(landing_dir):                       # Wrong release ID, or nothing has landed yet?
        raise FileNotFoundError(f"No landing folder at {landing_dir}")  # Fail clearly rather than record nothing.

    # Create the table on first run; later runs leave it as it is. Safe to re-run.
    spark.sql(f"""
        CREATE TABLE IF NOT EXISTS {table} (
            release_id STRING NOT NULL, file_name STRING NOT NULL, file_path STRING NOT NULL,
            vintage INT NOT NULL, size_bytes BIGINT NOT NULL, sha256 STRING NOT NULL,
            zip_members ARRAY<STRING> NOT NULL, uncompressed_bytes BIGINT NOT NULL,
            landed_at TIMESTAMP NOT NULL, manifested_at TIMESTAMP NOT NULL,
            manifest_run_id STRING NOT NULL, job_run_id STRING
        )
        COMMENT 'One row per vendor file landed in the Volume: checksum, size, contents, arrival time.'
    """)

    # Checksums already recorded for this release, keyed by file name, so we can spot repeats and changes.
    existing = {
        row.file_name: row.sha256                            # file name -> checksum recorded earlier
        for row in spark.table(table)                        # Read the manifest table...
        .where(f"release_id = '{args.release_id}'")          # ...only this release's rows...
        .select("file_name", "sha256")                       # ...only the two columns needed...
        .collect()                                           # ...into Python: at most a few dozen rows.
    }

    new_rows = []                                            # Rows to add in this run.
    for name in sorted(os.listdir(landing_dir)):             # Sorted so logs and processing order are predictable.
        path = os.path.join(landing_dir, name)               # Full path to the file.
        match = FILE_PATTERN.match(name)                     # Does the name fit sample_YYYY.zip?
        if not match:                                        # Anything else (e.g. ._ macOS files) is noise.
            print(f"WARNING: ignoring unexpected file {name}")  # Reported, so it's visible in the job log...
            continue                                         # ...but never recorded or loaded.

        vintage = int(match.group(1))                        # The year from the file name, as an integer.
        checksum = sha256_of(path)                           # Fingerprint the file as it is now.

        if name in existing:                                 # Already recorded for this release?
            if existing[name] == checksum:                   # Same bytes as before:
                print(f"unchanged: {name}")                  # nothing to do, re-running is harmless.
                continue
            raise RuntimeError(                              # Same name, different bytes: a raw file changed.
                f"{name} changed since it was manifested "   # The landing zone must be immutable, so this
                f"({existing[name][:12]}… -> {checksum[:12]}…). "  # is treated as an error, not quietly accepted.
                "Land changed vendor files under a new release_id."
            )

        members, uncompressed = describe_zip(path, vintage)  # Check contents and get the unzipped size.
        stat = os.stat(path)                                 # Size and modification time from the filesystem.
        new_rows.append((                                    # One tuple per file, in MANIFEST_SCHEMA order.
            args.release_id, name, path, vintage,
            stat.st_size, checksum, members, uncompressed,
            datetime.fromtimestamp(stat.st_mtime, timezone.utc),  # Volume write time = when it landed.
            now, run_id, args.job_run_id,
        ))
        print(f"recorded: {name}  {stat.st_size:,} bytes  sha256 {checksum[:12]}…")  # Progress in the job log.

    if new_rows:                                             # Only write if there's something new.
        spark.createDataFrame(new_rows, MANIFEST_SCHEMA) \
            .write.mode("append").saveAsTable(table)         # Append: earlier rows are history, never overwritten.
    print(f"Done: {len(new_rows)} new, {len(existing)} already recorded for {args.release_id}.")  # Summary line.


if __name__ == "__main__":                                   # Run main() only when executed as a script,
    main()                                                   # not when imported (e.g. by tests later).