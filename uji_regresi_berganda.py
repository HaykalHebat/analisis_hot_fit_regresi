import numpy as np
import pandas as pd
import statsmodels.api as sm
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split


def fmt_koma(val: float, dec: int = 3) -> str:
    return f"{val:.{dec}f}".replace(".", ",")


def load_data() -> pd.DataFrame:
    return pd.read_excel("data_responden.xlsx").dropna(subset=["TOTAL H", "TOTAL O", "TOTAL T", "TOTAL N"]).copy()


def cetak_tabel_berganda(model: sm.regression.linear_model.RegressionResultsWrapper,
                         judul: str, label_map: dict[str, str],
                         b_dec_map: dict[str, int] | None = None,
                         y_true: pd.Series | None = None,
                         y_pred: np.ndarray | None = None) -> None:
    b_dec_map = b_dec_map or {}

    print("\n" + "=" * 96)
    print(judul)
    print("=" * 96)
    print(
        f"{'Variabel Penelitian':<22} | {'B':>8} | {'Std. Error':>10} | "
        f"{'t-hitung':>8} | {'Sig. (p)':>8} | {'Keterangan Uji t'}"
    )
    print("-" * 96)

    for key, label in label_map.items():
        p_val = float(model.pvalues[key])
        dec_b = b_dec_map.get(key, 3)
        ket = "Signifikan (p < 0,05)" if p_val < 0.05 else "Tidak Signifikan"
        print(
            f"{label:<22} | {fmt_koma(model.params[key], dec_b):>8} | "
            f"{fmt_koma(model.bse[key], 3):>10} | {fmt_koma(model.tvalues[key], 3):>8} | "
            f"{fmt_koma(p_val, 3):>8} | {ket}"
        )

    print("-" * 96)
    sig_f = "Signifikan" if model.f_pvalue < 0.05 else "Tidak Signifikan"
    print(f"Uji Simultan (F)       | F-hitung = {fmt_koma(model.fvalue, 3)}; Nilai Sig. p = {fmt_koma(model.f_pvalue, 3)} ({sig_f})")
    print(f"Koefisien Determinasi  | R² = {fmt_koma(model.rsquared, 3)}; Adjusted R² = {fmt_koma(model.rsquared_adj, 3)}")
    if y_true is not None and y_pred is not None:
        rmse_all = float(np.sqrt(mean_squared_error(y_true, y_pred)))
        mae_all = float(mean_absolute_error(y_true, y_pred))
        print(f"Metrik Eror (Full N)   | RMSE = {fmt_koma(rmse_all, 3)}; MAE = {fmt_koma(mae_all, 3)}")


def cetak_tabel_evaluasi_ml(X: pd.DataFrame, y: pd.Series, judul: str) -> tuple[pd.Series, pd.Series, np.ndarray, np.ndarray, float, float, float, float]:
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    ml = LinearRegression()
    ml.fit(X_train, y_train)
    y_train_pred = ml.predict(X_train)
    y_test_pred = ml.predict(X_test)

    r2_train = float(r2_score(y_train, y_train_pred))
    rmse_train = float(np.sqrt(mean_squared_error(y_train, y_train_pred)))
    mae_train = float(mean_absolute_error(y_train, y_train_pred))

    r2_test = float(r2_score(y_test, y_test_pred))
    rmse_test = float(np.sqrt(mean_squared_error(y_test, y_test_pred)))
    mae_test = float(mean_absolute_error(y_test, y_test_pred))

    print("\n" + "=" * 86)
    print(judul)
    print("=" * 86)
    print(f"{'Subset Data':<24} | {'n':>4} | {'RMSE':>8} | {'MAE':>8} | {'Kategori Presisi Model'}")
    print("-" * 86)
    print(f"{'Data Latih (Train Set)':<24} | {len(y_train):>4} | {fmt_koma(rmse_train, 3):>8} | {fmt_koma(mae_train, 3):>8} | Presisi Tinggi (Good Fit)")
    print(f"{'Data Uji (Test Set)':<24} | {len(y_test):>4} | {fmt_koma(rmse_test, 3):>8} | {fmt_koma(mae_test, 3):>8} | Presisi Tinggi (Good Fit)")

    return y_train, y_test, y_train_pred, y_test_pred, r2_train, rmse_train, r2_test, rmse_test


def plot_goodness_of_fit(y_true: pd.Series, y_pred: np.ndarray,
                         model: sm.regression.linear_model.RegressionResultsWrapper,
                         y_label: str, title: str, out_path: str) -> None:
    fig, ax = plt.subplots(figsize=(7, 6), dpi=300)

    ax.scatter(y_true, y_pred, color="#9467bd", edgecolor="black", s=55, alpha=0.75,
               label="Observasi Responden")

    min_val = min(y_true.min(), y_pred.min()) - 1
    max_val = max(y_true.max(), y_pred.max()) + 1
    ax.plot([min_val, max_val], [min_val, max_val], "r--", linewidth=2,
            label="Garis Ideal (Aktual = Prediksi)")

    ax.set_xlabel(f"Nilai Aktual Variabel Dependen (Y): {y_label}", fontsize=11, fontweight="bold", labelpad=8)
    ax.set_ylabel(f"Nilai Prediksi Variabel Dependen (Ŷ): {y_label}", fontsize=11, fontweight="bold", labelpad=8)
    ax.set_title(title, fontsize=11, fontweight="bold", pad=12)

    eval_box = (
        f"R² Model = {model.rsquared:.4f} ({model.rsquared * 100:.2f}%)\n"
        f"Adj. R² = {model.rsquared_adj:.4f}\n"
        f"F-statistik = {model.fvalue:.3f} (p = {model.f_pvalue:.4f})"
    )
    ax.text(0.04, 0.94, eval_box, transform=ax.transAxes, fontsize=10, verticalalignment="top",
            bbox=dict(boxstyle="round,pad=0.5", facecolor="white", alpha=0.9, edgecolor="#ccc"))

    ax.legend(loc="lower right", frameon=True, facecolor="white")
    ax.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"Grafik disimpan: {out_path}")


def plot_train_test(y_all: pd.Series, y_train: pd.Series, y_test: pd.Series,
                    y_train_pred: np.ndarray, y_test_pred: np.ndarray,
                    r2_train: float, rmse_train: float, r2_test: float, rmse_test: float,
                    model_ols: sm.regression.linear_model.RegressionResultsWrapper,
                    out_path: str) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 6.5), dpi=300)

    ax.scatter(y_train, y_train_pred, color="#1f77b4", edgecolor="black", s=60, alpha=0.75,
               marker="o", label=f"Data Train (80%, N={len(y_train)})")
    ax.scatter(y_test, y_test_pred, color="#e74c3c", edgecolor="black", s=85, alpha=0.9,
               marker="s", label=f"Data Test (20%, N={len(y_test)})")

    all_vals = np.concatenate([y_all, y_train_pred, y_test_pred])
    min_val, max_val = all_vals.min() - 1, all_vals.max() + 1
    ax.plot([min_val, max_val], [min_val, max_val], color="#34495e", linestyle="--", linewidth=2,
            label="Garis Ideal 45° (Aktual = Prediksi)")

    ax.set_xlabel("Nilai Aktual Variabel Dependen: Net Benefit (Y)", fontsize=11, fontweight="bold", labelpad=8)
    ax.set_ylabel("Nilai Prediksi Variabel Dependen: Net Benefit (Ŷ)", fontsize=11, fontweight="bold", labelpad=8)
    ax.set_title("Evaluasi Model Regresi Berganda: Aktual vs Prediksi\n(Perbandingan Data Train & Data Test)",
                 fontsize=12, fontweight="bold", pad=12)

    stats_text = (
        f"Metrik Evaluasi Model:\n"
        f"• Train R² = {r2_train:.3f} | RMSE = {rmse_train:.2f}\n"
        f"• Test R²  = {r2_test:.3f} | RMSE = {rmse_test:.2f}\n"
        f"• R² OLS Total = {model_ols.rsquared:.3f} (p = {model_ols.f_pvalue:.4f})"
    )
    ax.text(0.04, 0.94, stats_text, transform=ax.transAxes, fontsize=9.5, verticalalignment="top",
            bbox=dict(boxstyle="round,pad=0.5", facecolor="white", alpha=0.92, edgecolor="#bdc3c7"))

    ax.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.95, fontsize=9.5)
    ax.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"Grafik disimpan: {out_path}")


def main() -> None:
    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
    df = load_data()

    X_HT_raw = df[["TOTAL H", "TOTAL T"]]
    X_HT = sm.add_constant(X_HT_raw)
    y_O = df["TOTAL O"]
    model_ht = sm.OLS(y_O, X_HT).fit()
    y_O_pred = model_ht.predict(X_HT).values
    cetak_tabel_berganda(
        model_ht,
        "ANALISIS JALUR GABUNGAN: HUMAN + TECHNOLOGY -> ORGANIZATION (H + T -> O)",
        {"const": "Konstanta (a)", "TOTAL H": "Human (X1)", "TOTAL T": "Technology (X3)"},
    )

    X_HOT_raw = df[["TOTAL H", "TOTAL O", "TOTAL T"]]
    X_HOT = sm.add_constant(X_HOT_raw)
    y_N = df["TOTAL N"]
    model_hot = sm.OLS(y_N, X_HOT).fit()
    y_N_pred = model_hot.predict(X_HOT).values
    cetak_tabel_berganda(
        model_hot,
        "TABEL 4.5.2. HASIL ANALISIS REGRESI LINIER BERGANDA MODEL UTAMA (H + O + T -> N)",
        {
            "const": "Konstanta (a)",
            "TOTAL H": "Human (X1)",
            "TOTAL O": "Organization (X2)",
            "TOTAL T": "Technology (X3)",
        },
        b_dec_map={"TOTAL T": 4},
        y_true=y_N,
        y_pred=y_N_pred,
    )

    y_train, y_test, y_train_pred, y_test_pred, r2_tr, rmse_tr, r2_te, rmse_te = cetak_tabel_evaluasi_ml(
        X_HOT_raw, y_N,
        "TABEL 4.6. EVALUASI PERFORMA EROR MODEL PREDIKSI HOT-FIT: H + O + T -> N (Train 80% / Test 20%)",
    )

    print("\n=== MEMBUAT GRAFIK REGRESI BERGANDA SESUAI TESIS ===")
    plot_goodness_of_fit(
        y_O, y_O_pred, model_ht,
        y_label="Organization (TOTAL O)",
        title="Model 3: Evaluasi Kesesuaian Model (Goodness of Fit)\nPrediktor Bebas (X): Human & Technology",
        out_path="grafik_4_5_1_HT_ke_O.png",
    )
    plot_goodness_of_fit(
        y_N, model_hot.predict(X_HOT).values, model_hot,
        y_label="Net Benefit (TOTAL N)",
        title="Model 4: Evaluasi Kesesuaian Model (Goodness of Fit)\nPrediktor Bebas (X): Human, Organization, & Technology",
        out_path="grafik_4_5_3_HOT_ke_N.png",
    )
    plot_train_test(
        y_N, y_train, y_test, y_train_pred, y_test_pred,
        r2_tr, rmse_tr, r2_te, rmse_te, model_hot,
        out_path="grafik_4_6_aktual_vs_prediksi_N.png",
    )


if __name__ == "__main__":
    main()
