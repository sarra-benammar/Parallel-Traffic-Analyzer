"""Sequential reference implementation; accepts Wireshark and feature CSV/TSV."""
import csv
import sys
import time
from collections import defaultdict
from traffic_schema import read_header, detect_format, normalize_row

SEUIL_DEST_SCAN = 50
SEUIL_BYTES_PIC = 1_000_000
SEUIL_BURST = 500
WINDOW_S = 10


def analyze(path):
    t0 = time.time()
    headers, delimiter = read_header(path)
    fmt = detect_format(headers)
    total = rows_valid = rows_rejected = length_seen = 0
    total_bytes = 0.0
    src_dest = defaultdict(set)
    src_bytes = defaultdict(float)
    src_packets = defaultdict(int)
    src_windows = defaultdict(int)      # (src, window_index) -> packets, same 10 s windows as Spark
    proto_counts = defaultdict(int)

    with open(path, "r", encoding="utf-8-sig", errors="replace", newline="") as f:
        reader = csv.DictReader(f, delimiter=delimiter)
        for raw in reader:
            try:
                row = normalize_row(raw, headers, fmt)
            except Exception:
                rows_rejected += 1
                continue
            rows_valid += 1
            total += 1
            length = row["Length"]
            if length is not None:
                length_seen += 1
                total_bytes += length
            src, dst, proto = row["Source"], row["Destination"], row["Protocol"]
            if src:
                src_packets[src] += 1
                if dst:
                    src_dest[src].add(dst)
                if length is not None:
                    src_bytes[src] += length
                if row["Time"] is not None:
                    src_windows[(src, int(row["Time"] // WINDOW_S))] += 1
            if proto:
                proto_counts[proto] += 1

    # Byte volume exists as soon as at least one row has a usable length (same as Spark's SUM).
    bytes_available = length_seen > 0
    scans = sorted([(s, len(d)) for s, d in src_dest.items() if len(d) > SEUIL_DEST_SCAN], key=lambda x: -x[1])
    pics = (sorted([(s, b) for s, b in src_bytes.items() if b > SEUIL_BYTES_PIC], key=lambda x: -x[1])
            if bytes_available else [])
    bursts = sorted([(s, c) for (s, _), c in src_windows.items() if c > SEUIL_BURST], key=lambda x: -x[1])
    dt = time.time() - t0
    return {"temps": dt, "paquets": total, "bytes": total_bytes if bytes_available else None,
            "debit_paquets_s": total / dt if dt else 0, "scans": scans, "pics": pics, "bursts": bursts,
            "protos": dict(proto_counts), "format": fmt, "rows_valid": rows_valid,
            "rows_rejected": rows_rejected, "bytes_available": bytes_available,
            "sources_available": bool(src_packets)}


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else "data/Midterm_53_group.csv"
    res = analyze(path)
    print(f"Format détecté : {res['format']}")
    print(f"Temps : {res['temps']:.2f} s | Paquets/lignes : {res['paquets']:,} | Débit : {res['debit_paquets_s']:,.0f} lignes/s")
    print(f"Volume total : {res['bytes'] if res['bytes'] is not None else 'Indisponible (taille normalisée ou absente)'}")
    print(f"Scans : {len(res['scans'])} | Pics : {len(res['pics'])} | Rafales : {len(res['bursts'])}")
    print(f"Protocoles : {res['protos']}")