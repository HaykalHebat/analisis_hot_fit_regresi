import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from statsmodels.stats.diagnostic import lilliefors
from statsmodels.stats.outliers_influence import variance_inflation_factor


def load_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, list[str], str]:
    df = pd.read_excel("data_responden.xlsx")
    x_cols = ["TOTAL H", "TOTAL O", "TOTAL T"]
    y_col = "TOTAL N"
    df_clean = df.dropna(subset=x_cols + [y_col]).copy()
    return df_clean, df_clean[x_cols], df_clean[y_col], x_cols, y_col


def uji_normalitas_ks(residuals: np.ndarray) -> dict:
    res = np.asarray(residuals, dtype=float)
    n = len(res)
    mean = float(np.mean(res))
    if abs(mean) < 1e-12:
        mean = 0.0
    std = float(np.std(res, ddof=1))

    res_sorted = np.sort(res)
    cdf_emp_hi = np.arange(1, n + 1) / n
    cdf_emp_lo = np.arange(0, n) / n
    cdf_theo = stats.norm.cdf(res_sorted, loc=mean, scale=std)

    d_pos = float(np.max(cdf_emp_hi - cdf_theo))
    d_neg = float(np.min(cdf_emp_lo - cdf_theo))
    d_abs = float(max(abs(d_pos), abs(d_neg)))

    _, p_std = stats.kstest(res, "norm", args=(mean, std))
    _, p_lil = lilliefors(res, dist="norm")

    return {
        "N": n,
        "mean": mean,
        "std": std,
        "d_abs": d_abs,
        "d_pos": d_pos,
        "d_neg": d_neg,
        "p_std": float(p_std),
        "p_lil": float(p_lil),
    }


def uji_multikolinearitas(X: pd.DataFrame) -> pd.DataFrame:
    X_const = sm.add_constant(X)
    rows = []
    for i, col in enumerate(X.columns, start=1):
        vif = float(variance_inflation_factor(X_const.values, i))
        tol = 1.0 / vif
        status = "Bebas Multikolinearitas" if (tol > 0.10 and vif < 10.0) else "Terjadi Multikolinearitas"
        rows.append({"Variabel": col, "Tolerance": tol, "VIF": vif, "Kesimpulan": status})
    return pd.DataFrame(rows)


def uji_heteroskedastisitas_glejser(X: pd.DataFrame, residuals: np.ndarray) -> pd.DataFrame:
    X_const = sm.add_constant(X)
    model_glejser = sm.OLS(np.abs(residuals), X_const).fit()
    rows = []
    for name in X_const.columns:
        p_val = float(model_glejser.pvalues[name])
        status = "-" if name == "const" else (
            "Tidak Terjadi Heteroskedastisitas" if p_val > 0.05 else "Terjadi Heteroskedastisitas"
        )
        rows.append({
            "Variabel": "Konstanta" if name == "const" else name,
            "B": float(model_glejser.params[name]),
            "t_hitung": float(model_glejser.tvalues[name]),
            "p_value": p_val,
            "Kesimpulan": status,
        })
    return pd.DataFrame(rows)


def uji_linieritas(df: pd.DataFrame, x_cols: list[str], y_col: str) -> pd.DataFrame:
    y_vals = df[y_col].values
    n = len(y_vals)
    rows = []

    for col in x_cols:
        x_vals = df[col].values
        groups = df.groupby(col)[y_col]
        k = len(groups)

        ss_within = sum(float(((g - g.mean()) ** 2).sum()) for _, g in groups)
        df_within = n - k

        slope, intercept, _, _, _ = stats.linregress(x_vals, y_vals)
        ss_reg_resid = float(np.sum((y_vals - (intercept + slope * x_vals)) ** 2))

        ss_dev = ss_reg_resid - ss_within
        df_dev = k - 2

        f_dev = (ss_dev / df_dev) / (ss_within / df_within)
        p_dev = float(1.0 - stats.f.cdf(f_dev, df_dev, df_within))
        status = "Hubungan Linier" if p_dev > 0.05 else "Tidak Linier"

        rows.append({
            "Pasangan": f"{col} -> {y_col}",
            "F_Deviation": float(f_dev),
            "p_value": p_dev,
            "Kesimpulan": status,
        })
    return pd.DataFrame(rows)


def main() -> None:
    df_clean, X, y, x_cols, y_col = load_data()
    model_ols = sm.OLS(y, sm.add_constant(X)).fit()
    residuals = model_ols.resid.values

    ks = uji_normalitas_ks(residuals)
    fmt_koma = lambda v, dec: f"{v:.{dec}f}".replace(".", ",")
    print("=" * 78)
    print("1. UJI NORMALITAS KOLMOGOROV-SMIRNOV DATA RESIDUAL (TABEL 4.3.1)")
    print("=" * 78)
    print(f"{'Parameter Pengujian':<38} | {'Nilai Statistik Residual':>24}")
    print("-" * 78)
    print(f"{'N (Jumlah Sampel)':<38} | {ks['N']:>24}")
    print(f"{'Normal Parameters (Mean)':<38} | {ks['mean']:>24.7f}")
    print(f"{'Normal Parameters (Std. Deviation)':<38} | {fmt_koma(ks['std'], 7):>24}")
    print(f"{'Absolute Test Statistic (D)':<38} | {fmt_koma(ks['d_abs'], 3):>24}")
    print(f"{'Positive Test Statistic':<38} | {fmt_koma(ks['d_pos'], 3):>24}")
    print(f"{'Negative Test Statistic':<38} | {fmt_koma(ks['d_neg'], 3):>24}")
    print(f"{'Asymp. Sig. (2-tailed / p-value)':<38} | {fmt_koma(ks['p_std'], 3):>24}")
    print("-" * 78)
    print(
        f"Kesimpulan (p-value = {fmt_koma(ks['p_std'], 3)} > 0,05) : "
        f"{'Residual Berdistribusi Normal' if ks['p_std'] > 0.05 else 'Tidak Normal'}"
    )

    df_vif = uji_multikolinearitas(X)
    print("\n" + "=" * 78)
    print("2. UJI MULTIKOLINEARITAS VARIABEL INDEPENDEN (TABEL 4.3.2)")
    print("=" * 78)
    print(f"{'Variabel':<14} | {'Tolerance':<10} | {'VIF':<10} | {'Kesimpulan'}")
    print("-" * 78)
    for _, r in df_vif.iterrows():
        print(f"{r['Variabel']:<14} | {r['Tolerance']:<10.3f} | {r['VIF']:<10.3f} | {r['Kesimpulan']}")

    df_glejser = uji_heteroskedastisitas_glejser(X, residuals)
    print("\n" + "=" * 78)
    print("3. UJI HETEROSKEDASTISITAS / UJI GLEJSER (TABEL 4.3.3)")
    print("=" * 78)
    print(f"{'Variabel':<14} | {'B':<8} | {'t-hitung':<8} | {'Sig. (p)':<8} | {'Kesimpulan'}")
    print("-" * 78)
    for _, r in df_glejser.iterrows():
        print(f"{r['Variabel']:<14} | {r['B']:<8.3f} | {r['t_hitung']:<8.3f} | {r['p_value']:<8.3f} | {r['Kesimpulan']}")

    df_lin = uji_linieritas(df_clean, x_cols, y_col)
    print("\n" + "=" * 78)
    print("4. UJI LINIERITAS / DEVIATION FROM LINEARITY (TABEL 4.3.4)")
    print("=" * 78)
    print(f"{'Pasangan Hubungan':<22} | {'F (Dev.)':<10} | {'Sig. (p)':<10} | {'Kesimpulan'}")
    print("-" * 78)
    for _, r in df_lin.iterrows():
        print(f"{r['Pasangan']:<22} | {r['F_Deviation']:<10.3f} | {r['p_value']:<10.3f} | {r['Kesimpulan']}")


if __name__ == "__main__":
    main()
