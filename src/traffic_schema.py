"""Automatic CSV/TSV traffic schema detection and normalization.
Supports Wireshark-like packet exports and one-hot/engineered-feature datasets.
"""
import csv
import re
import html
from functools import lru_cache

DELIMS = ",;\t|"


def clean_name(value):
    value = html.unescape(str(value or ""))
    value = value.replace("**", "").replace("_&#x70;", "p").replace("_&#x64;", "d")
    value = value.replace("&#x70;", "p").replace("&#x64;", "d").replace("&#x46;", "F").replace("&#x54;", "T")
    value = value.replace("\\_", "")
    return re.sub(r"[^a-z0-9]+", "", value.lower())


def read_header(path):
    """Return (header, delimiter). The delimiter is taken from the header line only,
    so commas/semicolons inside the 'Info' column can no longer fool the detection."""
    path = str(path)
    with open(path, "r", encoding="utf-8-sig", errors="replace", newline="") as f:
        first = f.readline().rstrip("\r\n")
    counts = {d: first.count(d) for d in DELIMS}
    delimiter = max(DELIMS, key=lambda d: counts[d]) if any(counts.values()) else ","
    if path.lower().endswith(".tsv") and counts["\t"]:
        delimiter = "\t"
    header = next(csv.reader([first], delimiter=delimiter), [])
    return header, delimiter


def detect_format(headers):
    names = {clean_name(h) for h in headers}
    raw_score = sum(x in names for x in ("time", "source", "destination", "protocol", "length", "info"))
    feature_score = sum(x in names for x in ("packetsize", "interarrivaltime", "meanpacketsize",
                                             "spectralentropy", "frequencybandenergy", "label"))
    if raw_score >= 3:
        return "wireshark"
    if feature_score >= 2 or any(n.startswith(("srcip", "dstip", "protocoltype")) for n in names):
        return "features"
    return "generic"


def _find(headers, aliases):
    lookup = {clean_name(h): h for h in headers}
    for alias in aliases:
        if clean_name(alias) in lookup:
            return lookup[clean_name(alias)]
    return None


def _truthy(value):
    return str(value).strip().lower() in {"true", "1", "yes", "y", "t"}


def _onehot_cols(headers, prefixes):
    """List of (header, decoded_suffix) for one-hot columns. Computed once, not per row."""
    out = []
    for h in headers:
        raw_name = html.unescape(str(h or "")).replace("**", "").strip("*_ ")
        for prefix in prefixes:
            p = prefix.strip("*_ ")
            if raw_name.lower().startswith(p.lower()) and len(raw_name) > len(p):
                out.append((h, raw_name[len(p):].lstrip("_-")))
                break
    return out


def _decode_onehot(row, cols):
    for h, suffix in cols:
        if _truthy(row.get(h, "")):
            return suffix
    return None


def _number(value):
    try:
        if value is None or str(value).strip() == "":
            return None
        return float(str(value).replace(",", "."))
    except (ValueError, TypeError):
        return None


def _is_probably_normalized(value):
    return value is not None and 0 <= value <= 1


@lru_cache(maxsize=8)
def _columns(headers):
    """Column mapping computed once per header set (was recomputed for every row)."""
    return {
        "source": _find(headers, ["Source", "src_ip", "source_ip", "src", "ip_source"]),
        "dest": _find(headers, ["Destination", "dst_ip", "destination_ip", "dst", "ip_destination"]),
        "proto": _find(headers, ["Protocol", "protocol", "proto"]),
        "time": _find(headers, ["Time", "timestamp", "frame_time_epoch", "time_epoch"]),
        "length": _find(headers, ["Length", "frame_len", "packet_length", "length_bytes", "bytes"]),
        "packet_size": _find(headers, ["packet_size"]),
        "info": _find(headers, ["Info", "information", "details"]),
        "oh_src": _onehot_cols(headers, ["src_ip_", "source_ip_"]),
        "oh_dst": _onehot_cols(headers, ["dst_ip_", "destination_ip_"]),
        "oh_proto": _onehot_cols(headers, ["protocol_type_", "protocol_"]),
    }


def normalize_row(row, headers, fmt):
    c = _columns(tuple(headers))
    source = row.get(c["source"]) if c["source"] else _decode_onehot(row, c["oh_src"])
    dest = row.get(c["dest"]) if c["dest"] else _decode_onehot(row, c["oh_dst"])
    protocol = row.get(c["proto"]) if c["proto"] else _decode_onehot(row, c["oh_proto"])

    # A feature called packet_size is accepted as bytes only when it is not normalized.
    length = _number(row.get(c["length"])) if c["length"] else None
    if length is None and c["packet_size"]:
        candidate = _number(row.get(c["packet_size"]))
        if candidate is not None and not _is_probably_normalized(candidate):
            length = candidate

    time_value = _number(row.get(c["time"])) if c["time"] else None
    return {
        "Time": time_value,
        "Source": str(source).strip() if source not in (None, "") else None,
        "Destination": str(dest).strip() if dest not in (None, "") else None,
        "Protocol": str(protocol).strip().upper() if protocol not in (None, "") else None,
        "Length": length,
        "Info": row.get(c["info"]) if c["info"] else None,
        "_raw": row,
    }


def load_records(path):
    header, delimiter = read_header(path)
    fmt = detect_format(header)
    with open(path, "r", encoding="utf-8-sig", errors="replace", newline="") as f:
        reader = csv.DictReader(f, delimiter=delimiter)
        for row in reader:
            yield fmt, header, normalize_row(row, header, fmt)


def numeric_feature_columns(headers):
    excluded = {"label", "class", "target", "attack", "attacktype"}
    result = []
    for h in headers:
        n = clean_name(h)
        if n in excluded:
            continue
        if n.startswith(("srcip", "dstip", "protocoltype")) or n.startswith("tcpflags"):
            result.append(h)
        elif any(token in n for token in ("size", "interarrival", "port", "count", "entropy",
                                          "energy", "duration", "rate", "flag")):
            result.append(h)
    return result