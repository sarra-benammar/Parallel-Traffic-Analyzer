"""PySpark implementation with automatic header/format detection."""
import os, sys, time
os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
os.environ.setdefault("PYSPARK_DRIVER_PYTHON", sys.executable)

from traffic_schema import read_header, detect_format, clean_name

SEUIL_PORTS_SCAN = 50
SEUIL_BYTES_PIC = 1_000_000
SEUIL_PAQUETS_BURST = 500


def _quoted_col(name):
    """Reference a Spark column literally, including dots, hyphens or spaces."""
    from pyspark.sql import functions as F
    escaped = str(name).replace("`", "``")
    return F.col(f"`{escaped}`")


def _spark_bool(col):
    from pyspark.sql import functions as F
    return F.lower(col.cast("string")).isin("true", "1", "yes", "y", "t")


def analyze(path, n_workers=None):
    from pyspark.sql import SparkSession
    headers, delimiter = read_header(path)
    fmt = detect_format(headers)
    master = f"local[{n_workers}]" if n_workers else "local[*]"
    spark = (SparkSession.builder.appName("AnalyseReseauParallel").master(master)
             .config("spark.driver.host", "localhost")
             .config("spark.driver.bindAddress", "127.0.0.1")
             .config("spark.ui.enabled", "false")
             .config("spark.sql.session.timeZone", "UTC")
             .config("spark.python.worker.reuse", "true")
             .config("spark.sql.shuffle.partitions", "12").getOrCreate())
    spark.sparkContext.setLogLevel("ERROR")
    try:
        return _run(spark, path, delimiter, fmt)
    finally:
        spark.stop()   # always release the session, even on error


def _run(spark, path, delimiter, fmt):
    from pyspark.sql import functions as F
    t0 = time.time()
    # No inferSchema (saves a full extra pass); needed columns are cast explicitly below.
    # quote/escape = '"' so Wireshark 'Info' fields containing "" and commas parse correctly.
    df = (spark.read.option("header", True).option("sep", delimiter)
          .option("quote", '"').option("escape", '"').option("multiLine", False)
          .csv(path).cache())

    # Make column names unique/non-blank (positional, so true duplicates are handled).
    used, new_names = set(), []
    for i, c in enumerate(df.columns):
        base = c if c else f"column_{i}"
        new, j = base, 1
        while new in used:
            new = f"{base}_{j}"; j += 1
        used.add(new); new_names.append(new)
    df = df.toDF(*new_names)
    headers = df.columns
    norm = {clean_name(c): c for c in headers}

    def find(aliases):
        for a in aliases:
            if clean_name(a) in norm:
                return norm[clean_name(a)]
        return None

    def onehot(prefixes):
        cols = []
        for c in headers:
            raw_name = c.replace("**", "").strip("*_ ")
            for p in prefixes:
                p_clean = p.strip("*_ ")
                if raw_name.lower().startswith(p_clean.lower()) and len(raw_name) > len(p_clean):
                    suffix = raw_name[len(p_clean):].lstrip("_-")
                    cols.append(F.when(_spark_bool(_quoted_col(c)), F.lit(suffix)).otherwise(F.lit(None).cast("string")))
                    break
        return F.coalesce(*cols) if cols else F.lit(None).cast("string")

    src = find(["Source", "src_ip", "source_ip", "src", "ip_source"])
    dst = find(["Destination", "dst_ip", "destination_ip", "dst", "ip_destination"])
    proto = find(["Protocol", "proto"])
    tm = find(["Time", "timestamp", "frame_time_epoch", "time_epoch"])
    length = find(["Length", "frame_len", "packet_length", "length_bytes", "bytes"])

    if not src:
        df = df.withColumn("_Source", onehot(["src_ip_", "source_ip_"])); src = "_Source"
    if not dst:
        df = df.withColumn("_Destination", onehot(["dst_ip_", "destination_ip_"])); dst = "_Destination"
    if not proto:
        df = df.withColumn("_Protocol", onehot(["protocol_type_", "protocol_"])); proto = "_Protocol"
    if not length:
        ps = find(["packet_size"])
        if ps:
            # Normalized packet_size (0..1) is not a byte count.
            stats = df.agg(F.min(_quoted_col(ps).cast("double")).alias("mn"),
                           F.max(_quoted_col(ps).cast("double")).alias("mx")).first()
            if stats["mx"] is not None and (stats["mn"] < 0 or stats["mx"] > 1):
                length = ps

    df = (df.withColumn("_src", _quoted_col(src).cast("string"))
            .withColumn("_dst", _quoted_col(dst).cast("string"))
            .withColumn("_proto", F.upper(_quoted_col(proto).cast("string"))))
    if length:
        df = df.withColumn("_length", _quoted_col(length).cast("double"))
    else:
        df = df.withColumn("_length", F.lit(None).cast("double"))

    total = df.count()
    total_bytes = df.agg(F.sum("_length").alias("b")).first()["b"]
    protos = (df.filter(F.col("_proto").isNotNull()).groupBy("_proto")
              .agg(F.count("*").alias("count"), F.sum("_length").alias("bytes"))
              .orderBy(F.desc("count")).collect())
    scans_rows = (df.filter(F.col("_dst").isNotNull() & F.col("_src").isNotNull()).groupBy("_src")
                  .agg(F.countDistinct("_dst").alias("dest_distinctes"), F.count("*").alias("paquets_emis"))
                  .filter(F.col("dest_distinctes") > SEUIL_PORTS_SCAN)
                  .orderBy(F.desc("dest_distinctes")).collect())
    if total_bytes is not None:
        pics_rows = (df.filter(F.col("_src").isNotNull()).groupBy("_src")
                     .agg(F.sum("_length").alias("total_bytes"), F.count("*").alias("nb_paquets"))
                     .filter(F.col("total_bytes") > SEUIL_BYTES_PIC)
                     .orderBy(F.desc("total_bytes")).collect())
    else:
        pics_rows = []
    # 10-second windows only when an absolute timestamp column exists.
    if tm:
        c = _quoted_col(tm)
        ts = F.coalesce(c.cast("double").cast("timestamp"), c.cast("timestamp"))
        bursts_rows = (df.withColumn("_ts", ts)
                       .filter(F.col("_ts").isNotNull() & F.col("_src").isNotNull())
                       .groupBy("_src", F.window("_ts", "10 seconds")).count()
                       .filter(F.col("count") > SEUIL_PAQUETS_BURST)
                       .orderBy(F.desc("count")).collect())
    else:
        bursts_rows = []
    top_rows = (df.filter(F.col("_src").isNotNull()).groupBy("_src")
                .agg(F.count("*").alias("paquets")).orderBy(F.desc("paquets")).limit(10).collect())
    dt = time.time() - t0
    return {"temps": dt, "paquets": total, "bytes": total_bytes, "debit_paquets_s": total / dt if dt else 0,
            "protos": [(r["_proto"], r["count"], r["bytes"]) for r in protos],
            "scans": [(r["_src"], r["dest_distinctes"], r["paquets_emis"]) for r in scans_rows],
            "pics": [(r["_src"], r["total_bytes"], r["nb_paquets"]) for r in pics_rows],
            "bursts": [(r["_src"], r["count"]) for r in bursts_rows],
            "top_talkers": [(r["_src"], r["paquets"]) for r in top_rows], "format": fmt,
            "bytes_available": total_bytes is not None, "timestamp_available": tm is not None}


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else "data/Midterm_53_group.csv"
    n = int(sys.argv[2]) if len(sys.argv) > 2 else None
    res = analyze(path, n)
    print(f"Format détecté : {res['format']}")
    print(f"Temps : {res['temps']:.2f} s | Paquets/lignes : {res['paquets']:,} | Débit : {res['debit_paquets_s']:,.0f} lignes/s")
    print(f"Volume : {res['bytes'] if res['bytes'] is not None else 'Indisponible'}")
    print(f"Scans : {len(res['scans'])} | Pics : {len(res['pics'])} | Rafales temporelles : {len(res['bursts'])}")
    print(f"Protocoles : {res['protos']}")
    