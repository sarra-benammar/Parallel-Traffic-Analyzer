"""K-means anomaly detection for packet captures and engineered-feature CSVs."""
import os, sys, time
os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
os.environ.setdefault("PYSPARK_DRIVER_PYTHON", sys.executable)
from traffic_schema import read_header, detect_format, clean_name, numeric_feature_columns


def detect(path, k=5):
    from pyspark.sql import SparkSession, functions as F
    from pyspark.ml.feature import VectorAssembler, StandardScaler
    from pyspark.ml.clustering import KMeans
    from pyspark.ml.linalg import Vectors

    def q(name):  # literal column reference (dots/spaces safe)
        return F.col("`" + str(name).replace("`", "``") + "`")

    headers, delimiter = read_header(path)
    fmt = detect_format(headers)
    spark = (SparkSession.builder.appName("KMeansAnomaly").master("local[*]")
             .config("spark.driver.host", "localhost")
             .config("spark.driver.bindAddress", "127.0.0.1")
             .config("spark.ui.enabled", "false")
             .config("spark.sql.shuffle.partitions", "12").getOrCreate())
    spark.sparkContext.setLogLevel("ERROR")
    try:
        t0 = time.time()
        # inferSchema stays ON here: True/False one-hot columns become booleans (castable to double).
        df = (spark.read.option("header", True).option("inferSchema", True).option("sep", delimiter)
              .option("quote", '"').option("escape", '"').csv(path).cache())
        cols = df.columns
        norm = {clean_name(c): c for c in cols}
        src = next((norm[clean_name(x)] for x in ["Source", "src_ip", "source_ip"] if clean_name(x) in norm), None)

        if fmt == "wireshark" and src:
            dest = norm.get("destination")
            proto = norm.get("protocol")
            length = norm.get("length")
            tm = norm.get("time")
            aggs = [F.count("*").alias("nb_paquets")]
            if length:
                lc = q(length).cast("double")
                aggs += [F.sum(lc).alias("total_bytes"), F.avg(lc).alias("avg_bytes"), F.stddev(lc).alias("std_bytes")]
            if dest:
                aggs += [F.countDistinct(q(dest)).alias("dest_distinctes")]
            if proto:
                aggs += [F.countDistinct(q(proto)).alias("protos_distincts")]
            if tm:
                tc = q(tm).cast("double")
                aggs += [F.min(tc).alias("t_min"), F.max(tc).alias("t_max")]
            features_df = df.groupBy(q(src)).agg(*aggs).withColumnRenamed(src, "Source")
            for c in ["total_bytes", "avg_bytes", "std_bytes", "dest_distinctes", "protos_distincts"]:
                if c not in features_df.columns:
                    features_df = features_df.withColumn(c, F.lit(0.0))
            if "t_min" in features_df.columns:
                features_df = features_df.withColumn("duree", F.col("t_max") - F.col("t_min")).drop("t_min", "t_max")
            else:
                features_df = features_df.withColumn("duree", F.lit(0.0))
            features_df = features_df.na.fill(0.0, ["std_bytes", "avg_bytes", "total_bytes"])
            feature_cols = ["nb_paquets", "total_bytes", "avg_bytes", "std_bytes",
                            "dest_distinctes", "protos_distincts", "duree"]
            group_count = features_df.count()
        else:
            # Feature datasets: cluster observations directly. Labels/targets are excluded (no leakage).
            feature_cols = numeric_feature_columns(cols)
            if not feature_cols:
                raise ValueError("Aucune colonne de caractéristiques reconnue pour K-means.")
            sel = [q(c).cast("double").alias(c) for c in feature_cols]
            if src and src not in feature_cols:
                sel.append(q(src).cast("string").alias("Source"))   # keep the id column (was dropped before)
            features_df = (df.select(*sel).na.drop(subset=feature_cols)
                           .withColumn("_observation_id", F.monotonically_increasing_id()))
            if "Source" not in features_df.columns:
                features_df = features_df.withColumn(
                    "Source", F.concat(F.lit("observation_"), F.col("_observation_id").cast("string")))
            group_count = features_df.count()

        if group_count < 2:
            raise ValueError(f"K-means nécessite au moins 2 observations; trouvé : {group_count}")
        k = max(2, min(int(k), group_count))
        assembler = VectorAssembler(inputCols=feature_cols, outputCol="features_raw", handleInvalid="skip")
        assembled = assembler.transform(features_df)
        scaler = StandardScaler(inputCol="features_raw", outputCol="features", withStd=True, withMean=True)
        scaled = scaler.fit(assembled).transform(assembled)
        model = KMeans(k=k, seed=42, featuresCol="features").fit(scaled)
        predictions = model.transform(scaled)
        centers = model.clusterCenters()

        def distance(feat, pred):
            return float(Vectors.squared_distance(feat, Vectors.dense(centers[int(pred)])) ** 0.5)

        dist_udf = F.udf(distance, "double")
        predictions = predictions.withColumn("distance", dist_udf("features", "prediction"))
        threshold = predictions.approxQuantile("distance", [0.95], 0.01)[0]
        anomaly_rows = (predictions.filter(F.col("distance") > threshold)
                        .select("Source", "prediction", "distance").orderBy(F.desc("distance")).limit(20).collect())
        cluster_sizes = predictions.groupBy("prediction").count().orderBy("prediction").collect()
        dt = time.time() - t0
        return {"temps": dt, "n_ips": group_count, "seuil": threshold,
                "anomalies": [(r["Source"], r["prediction"], r["distance"]) for r in anomaly_rows],
                "clusters": [(r["prediction"], r["count"]) for r in cluster_sizes],
                "format": fmt, "features": feature_cols}
    finally:
        spark.stop()


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else "data/Midterm_53_group.csv"
    res = detect(path)
    print(f"Format détecté : {res['format']}")
    print(f"Temps : {res['temps']:.2f} s | Observations analysées : {res['n_ips']:,} | Seuil : {res['seuil']:.4f}")
    print(f"Caractéristiques : {res['features']}")
    print(f"Clusters : {res['clusters']}")
    print("Top anomalies :")
    for source, cluster, distance in res["anomalies"]:
        print(f"  {str(source):25s} | cluster {cluster} | distance {distance:.3f}")