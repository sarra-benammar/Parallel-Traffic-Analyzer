"""Compare sequential Python and PySpark on the same detected traffic format."""
import os, sys, time
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sequential import analyze as seq_analyze
from parallel import analyze as par_analyze

WORKERS = [1, 2, 4, 8]
OUT = "outputs"
os.makedirs(OUT, exist_ok=True)


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "data/Midterm_53_group.csv"
    print("=== Analyse séquentielle ===")
    seq = seq_analyze(path)
    print(f"Format : {seq['format']} | Temps : {seq['temps']:.2f}s | Débit : {seq['debit_paquets_s']:,.0f} lignes/s")
    parallel = {}
    for w in WORKERS:
        print(f"=== Analyse PySpark ({w} workers) ===")
        try:
            p = par_analyze(path, w)
            parallel[w] = p
            print(f"Temps : {p['temps']:.2f}s | Débit : {p['debit_paquets_s']:,.0f} lignes/s")
        except Exception as e:
            print(f"Essai {w} workers impossible : {e}")
    if not parallel:
        raise RuntimeError("Aucun essai PySpark n'a abouti.")
    best_w = min(parallel, key=lambda w: parallel[w]["temps"])
    best = parallel[best_w]
    speedup = seq["temps"] / best["temps"] if best["temps"] else 0
    gain = ((seq["temps"] - best["temps"]) / seq["temps"] * 100) if seq["temps"] else 0
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("Séquentiel vs PySpark — Analyse de trafic réseau", fontsize=14, fontweight="bold")
    axes[0,0].bar(["Séquentiel", f"PySpark ({best_w} workers)"], [seq["temps"], best["temps"]])
    axes[0,0].set_ylabel("Temps (s)"); axes[0,0].set_title(f"Temps (speedup = {speedup:.2f}x)"); axes[0,0].grid(axis="y", alpha=.3)
    axes[0,1].bar(["Séquentiel", f"PySpark ({best_w} workers)"], [seq["debit_paquets_s"], best["debit_paquets_s"]])
    axes[0,1].set_ylabel("Lignes/s"); axes[0,1].set_title("Débit"); axes[0,1].grid(axis="y", alpha=.3)
    axes[1,0].plot(list(parallel), [parallel[w]["temps"] for w in parallel], marker="o", label="PySpark")
    axes[1,0].axhline(seq["temps"], linestyle="--", label="Séquentiel")
    axes[1,0].set_xlabel("Workers"); axes[1,0].set_ylabel("Temps (s)"); axes[1,0].set_title("Scalabilité"); axes[1,0].legend(); axes[1,0].grid(alpha=.3)
    axes[1,1].bar(["Scans", "Pics", "Rafales"], [len(seq["scans"]), len(seq["pics"]), len(seq["bursts"])])
    axes[1,1].set_ylabel("Nombre détecté"); axes[1,1].set_title("Détections séquentielles"); axes[1,1].grid(axis="y", alpha=.3)
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "comparaison.png"), dpi=150, bbox_inches="tight"); plt.close()
    rows = [{"Méthode":"Séquentiel", "Temps (s)":round(seq["temps"],2), "Débit (lignes/s)":round(seq["debit_paquets_s"]), "Speedup":1.0}]
    for w, p in parallel.items():
        rows.append({"Méthode":f"PySpark {w} workers", "Temps (s)":round(p["temps"],2), "Débit (lignes/s)":round(p["debit_paquets_s"]), "Speedup":round(seq["temps"]/p["temps"],2) if p["temps"] else 0})
    result = pd.DataFrame(rows)
    result.to_csv(os.path.join(OUT, "comparaison.csv"), index=False)
    print("\n=== BILAN ===")
    print(result.to_string(index=False))
    print(f"Meilleur PySpark : {best_w} workers | Speedup : {speedup:.2f}x | Gain : {gain:.2f}%")
    print(f"Format détecté : {seq['format']} | Lignes valides : {seq['rows_valid']} | Rejetées : {seq['rows_rejected']}")
    print(f"Graphiques : {OUT}/comparaison.png")

if __name__ == "__main__":
    main()
