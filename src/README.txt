AUTOMATIC TRAFFIC CSV DETECTION

Files:
- traffic_schema.py: detects headers and normalizes raw/feature-based schemas.
- sequential.py: sequential Python analysis.
- parallel.py: PySpark analysis.
- kmeans_anomaly.py: K-means anomaly detection.
- comparison.py: compares Python with PySpark and generates comparison outputs.

Supported input formats:
- CSV and TSV (comma, semicolon, tab, or pipe delimiters where detectable).
- Wireshark-like columns: Time, Source, Destination, Protocol, Length, Info.
- Engineered features: packet_size, inter_arrival_time, src_port, dst_port,
  packet_count_5s, mean_packet_size, spectral_entropy, frequency_band_energy,
  protocol_type_TCP/UDP and one-hot src_ip_*/dst_ip_* columns.

Run from this folder:
  python sequential.py path/to/traffic.csv
  python parallel.py path/to/traffic.csv
  python parallel.py path/to/traffic.csv 4
  python kmeans_anomaly.py path/to/traffic.csv
  python comparison.py path/to/traffic.csv

Important:
- A feature dataset without absolute timestamps cannot support true 10-second window burst detection.
- Normalized packet_size values (0..1) are not bytes; total byte volume and byte-based traffic peaks
  are reported unavailable rather than fabricated.
- Feature-based K-means clusters observations using available numeric/one-hot features. Wireshark
  K-means aggregates behavior by source IP as in the original approach.
- This package targets CSV/TSV exports, not native PCAP/PCAPNG files. Export those to CSV with
  Wireshark/tshark first.
