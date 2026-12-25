import numpy as np
import pandas as pd
import statsmodels.api as sm
import matplotlib.pyplot as plt


def fmt_koma(val: float, dec: int = 3) -> str:
    return f"{val:.{dec}f}".replace(".", ",")


def load_data() -> pd.DataFrame:
    return pd.read_excel("data_responden.xlsx").dropna(subset=["TOTAL H", "TOTAL O", "TOTAL T"]).copy()


def cetak_tabel_submodel(model: sm.regression.linear_model.RegressionResultsWrapper,
                         judul: str, var_key: str, var_label: str, p_dec: int = 3) -> None:
    r2 = float(model.rsquared)
    print("\n" + "=" * 86)
    print(judul)
    print("=" * 86)
    print(
        f"{'Variabel / Parameter':<22} | {'B':>8} | {'Std. Error':>10} | "
        f"{'t-hitung':>8} | {'Sig. (p)':>8} | {'R^2':>8}"
    )
    print("-" * 86)

    baris = [("const", "Konstanta (b0)", 3), (var_key, var_label, p_dec)]
    for key, label, dec_p in baris:
        print(
            f"{label:<22} | {fmt_koma(model.params[key], 3):>8} | "
            f"{fmt_koma(model.bse[key], 3):>10} | {fmt_koma(model.tvalues[key], 3):>8} | "
            f"{fmt_koma(model.pvalues[key], dec_p):>8} | {fmt_koma(r2, 3):>8}"
        )


def plot_regresi_sederhana(x: pd.Series, y: pd.Series,
                           model: sm.regression.linear_model.RegressionResultsWrapper,
                           x_name: str, y_name: str, title: str, out_path: str) -> None:
    fig, ax = plt.subplots(figsize=(8, 6), dpi=300)

    intercept = float(model.params.iloc[0])
    slope = float(model.params.iloc[1])
    r2 = float(model.rsquared)
    pval = float(model.pvalues.iloc[1])
    sig_status = "Signifikan (p < 0.05)" if pval < 0.05 else "Tidak Signifikan (p >= 0.05)"

    ax.scatter(x, y, color="#1f77b4", edgecolor="black", s=55, alpha=0.75,
               label=f"Data Responden (N={len(x)})")

    x_seq = np.linspace(x.min(), x.max(), 100)
    ax.plot(x_seq, intercept + slope * x_seq, color="#d62728", linewidth=2.2,
            label=f"Garis Regresi: Y = {intercept:.2f} + {slope:.2f}X")

    ax.set_xlabel(f"Variabel Bebas / Independen (X) : {x_name}", fontsize=11, fontweight="bold", labelpad=8)
    ax.set_ylabel(f"Variabel Terikat / Dependen (Y) : {y_name}", fontsize=11, fontweight="bold", labelpad=8)
    ax.set_title(title, fontsize=12, fontweight="bold", pad=12)

    stats_text = (
        f"Persamaan: Y = {intercept:.2f} + {slope:.2f}X\n"
        f"R² = {r2:.4f} ({r2 * 100:.2f}%)\n"
        f"p-value = {pval:.4f}\n"
        f"Status: {sig_status}"
    )
    ax.text(0.04, 0.94, stats_text, transform=ax.transAxes, fontsize=10, verticalalignment="top",
            bbox=dict(boxstyle="round,pad=0.5", facecolor="white", alpha=0.9, edgecolor="#ccc"))

    ax.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.9)
    ax.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"Grafik disimpan: {out_path}")


def main() -> None:
    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
    df = load_data()
    y_O = df["TOTAL O"]

    model1 = sm.OLS(y_O, sm.add_constant(df[["TOTAL H"]])).fit()
    cetak_tabel_submodel(
        model1,
        "TABEL 4.4.1. HASIL ESTIMASI PARAMETER REGRESI SUB-MODEL 1 (H -> O)",
        "TOTAL H",
        "Human (H)",
        p_dec=3,
    )

    model2 = sm.OLS(y_O, sm.add_constant(df[["TOTAL T"]])).fit()
    cetak_tabel_submodel(
        model2,
        "TABEL 4.4.2. HASIL ESTIMASI PARAMETER REGRESI SUB-MODEL 2 (T -> O)",
        "TOTAL T",
        "Technology (T)",
        p_dec=4,
    )

    print("\n=== MEMBUAT GRAFIK REGRESI SEDERHANA SESUAI TESIS ===")
    plot_regresi_sederhana(
        df["TOTAL H"], y_O, model1,
        x_name="Human (TOTAL H)", y_name="Organization (TOTAL O)",
        title="Model 1: Pengaruh Variabel Human terhadap Organization",
        out_path="grafik_4_4_1_H_ke_O.png",
    )
    plot_regresi_sederhana(
        df["TOTAL T"], y_O, model2,
        x_name="Technology (TOTAL T)", y_name="Organization (TOTAL O)",
        title="Model 2: Pengaruh Variabel Technology terhadap Organization",
        out_path="grafik_4_4_2_T_ke_O.png",
    )


if __name__ == "__main__":
    main()
