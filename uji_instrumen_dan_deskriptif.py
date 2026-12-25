import pandas as pd
from scipy import stats


def fmt_koma(val: float, dec: int = 3) -> str:
    return f"{val:.{dec}f}".replace(".", ",")


def load_data() -> pd.DataFrame:
    return pd.read_excel("data_responden.xlsx")


def hitung_validitas(df: pd.DataFrame, grup_item: dict[str, list[str]], r_tabel: float = 0.2404) -> pd.DataFrame:
    rows = []
    for var_name, items in grup_item.items():
        total_skor = df[items].sum(axis=1)
        for item in items:
            r_hit, p_val = stats.pearsonr(df[item], total_skor)
            status = "Valid" if (r_hit > r_tabel and p_val < 0.05) else "Tidak Valid"
            rows.append({
                "Variabel": var_name,
                "Kode Item": item,
                "r_hitung": float(r_hit),
                "r_tabel": r_tabel,
                "p_value": float(p_val),
                "Status": status,
            })
    return pd.DataFrame(rows)


def hitung_reliabilitas(df: pd.DataFrame, grup_item: dict[str, list[str]], batas: float = 0.60) -> pd.DataFrame:
    rows = []
    for var_name, items in grup_item.items():
        sub = df[items]
        k = len(items)
        sum_var_item = float(sub.var(ddof=1).sum())
        var_total = float(sub.sum(axis=1).var(ddof=1))
        alpha = (k / (k - 1)) * (1.0 - sum_var_item / var_total)
        status = "Reliabel" if alpha >= batas else "Cukup (Moderate)"
        rows.append({
            "Variabel": var_name,
            "Jumlah Item": k,
            "Alpha": float(alpha),
            "Batas Standar": batas,
            "Status": status,
        })
    return pd.DataFrame(rows)


def hitung_deskriptif(df: pd.DataFrame, total_cols: list[tuple[str, str]]) -> pd.DataFrame:
    rows = []
    for var_name, col in total_cols:
        s = df[col].dropna()
        rows.append({
            "Variabel": var_name,
            "Kode Data": col.replace(" ", "_"),
            "N": int(len(s)),
            "Min": int(s.min()),
            "Maks": int(s.max()),
            "Mean": float(s.mean()),
            "Std": float(s.std(ddof=1)),
        })
    return pd.DataFrame(rows)


def main() -> None:
    df = load_data()

    grup_item = {
        "Human (H)": [f"H{i}" for i in range(1, 10)],
        "Organization (O)": [f"O{i}" for i in range(10, 19)],
        "Technology (T)": [f"T{i}" for i in range(19, 28)],
        "Net Benefit (N)": [f"N{i}" for i in range(28, 37)],
    }

    df_val = hitung_validitas(df, grup_item)
    print("=" * 82)
    print("TABEL 4.1-1. HASIL UJI VALIDITAS INSTRUMEN PENELITIAN (36 ITEM)")
    print("=" * 82)
    print(f"{'Variabel':<18} | {'Kode':<6} | {'r_hitung':>8} | {'r_tabel':>8} | {'Sig. (p)':>8} | {'Status'}")
    print("-" * 82)
    for _, r in df_val.iterrows():
        print(
            f"{r['Variabel']:<18} | {r['Kode Item']:<6} | {fmt_koma(r['r_hitung'], 3):>8} | "
            f"{fmt_koma(r['r_tabel'], 4):>8} | {fmt_koma(r['p_value'], 3):>8} | {r['Status']}"
        )

    df_rel = hitung_reliabilitas(df, grup_item)
    print("\n" + "=" * 82)
    print("TABEL 4.1-2. HASIL UJI RELIABILITAS VARIABEL PENELITIAN")
    print("=" * 82)
    print(f"{'Variabel Penelitian':<20} | {'Item':>5} | {'Cronbach Alpha':>14} | {'Batas':>7} | {'Status Reliabilitas'}")
    print("-" * 82)
    for _, r in df_rel.iterrows():
        print(
            f"{r['Variabel']:<20} | {r['Jumlah Item']:>5} | {fmt_koma(r['Alpha'], 3):>14} | "
            f"{fmt_koma(r['Batas Standar'], 2):>7} | {r['Status']}"
        )

    total_cols = [
        ("Human", "TOTAL H"),
        ("Organization", "TOTAL O"),
        ("Technology", "TOTAL T"),
        ("Net Benefit", "TOTAL N"),
    ]
    df_desk = hitung_deskriptif(df, total_cols)
    print("\n" + "=" * 82)
    print("TABEL 4.2. STATISTIK DESKRIPTIF VARIABEL PENELITIAN HOT-FIT")
    print("=" * 82)
    print(f"{'Variabel':<14} | {'Simbol':<8} | {'N':>4} | {'Min':>5} | {'Maks':>5} | {'Mean':>8} | {'Std. Dev (S)'}")
    print("-" * 82)
    for _, r in df_desk.iterrows():
        print(
            f"{r['Variabel']:<14} | {r['Kode Data']:<8} | {r['N']:>4} | {r['Min']:>5} | "
            f"{r['Maks']:>5} | {r['Mean']:>8.2f} | {r['Std']:.2f}"
        )


if __name__ == "__main__":
    main()
