import numpy as np
import pandas as pd

PARAM_SPACE = {
    "z_n": (20, 200, "int"),         # ventana para media/desv/z-score del log-spread
    "ac_n": (10, 100, "int"),        # ventana para autocorrelacion lag-1 de las diferencias del spread
    "z_entry": (1.0, 3.0, "float"),  # umbral de z-score para entrar
    "disp_min": (0.0005, 0.01, "float"),  # dispersion minima (std del log-spread) exigida para operar
    "hold_max": (5, 100, "int"),     # barras maximas en posicion antes de cerrar por tiempo
}


def _rolling_autocorr1(x):
    # autocorrelacion lag-1 de una ventana, calculada solo con datos de esa
    # ventana (causal: rolling() ya garantiza que solo mira hacia atras).
    if len(x) < 3:
        return np.nan
    x0 = x[:-1]
    x1 = x[1:]
    x0m = x0 - x0.mean()
    x1m = x1 - x1.mean()
    denom = np.sqrt((x0m * x0m).sum() * (x1m * x1m).sum())
    if denom == 0:
        return np.nan
    return float((x0m * x1m).sum() / denom)


def indicators(df_a, df_b, z_n, ac_n, z_entry, disp_min, hold_max):
    common_idx = df_a.index.intersection(df_b.index)
    close_a = df_a["close"].reindex(common_idx)
    close_b = df_b["close"].reindex(common_idx)

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    spread = log_a - log_b  # s = log(usdcad) - log(usdjpy)
    spread_mean = spread.rolling(z_n, min_periods=z_n).mean()
    spread_std = spread.rolling(z_n, min_periods=z_n).std()
    zscore = (spread - spread_mean) / spread_std

    spread_diff = spread.diff()
    autocorr1 = spread_diff.rolling(ac_n, min_periods=ac_n).apply(
        _rolling_autocorr1, raw=True
    )

    out = pd.DataFrame(
        {
            "spread": spread,
            "spread_mean": spread_mean,
            "spread_std": spread_std,
            "zscore": zscore,
            "spread_diff": spread_diff,
            "autocorr1": autocorr1,
        },
        index=common_idx,
    )
    return out


def generate_signals(df_a, df_b, z_n, ac_n, z_entry, disp_min, hold_max):
    ind = indicators(df_a, df_b, z_n, ac_n, z_entry, disp_min, hold_max)
    idx = ind.index
    n = len(idx)

    z_vals = ind["zscore"].values
    ac_vals = ind["autocorr1"].values
    std_vals = ind["spread_std"].values

    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    position = 0  # 0 = flat, 1 = largo el spread (long A / short B), -1 = corto el spread
    bars_in_pos = 0

    for i in range(n):
        zi = z_vals[i]
        aci = ac_vals[i]
        stdi = std_vals[i]

        z_ok = not np.isnan(zi)
        ac_ok = not np.isnan(aci)
        std_ok = not np.isnan(stdi)

        if position == 0:
            if z_ok and ac_ok and std_ok and stdi > disp_min and aci < 0.0:
                if zi < -z_entry:
                    entradas_largo[i] = True
                    position = 1
                    bars_in_pos = 0
                elif zi > z_entry:
                    entradas_corto[i] = True
                    position = -1
                    bars_in_pos = 0
        else:
            bars_in_pos += 1
            time_stop = bars_in_pos >= hold_max
            ac_expired = ac_ok and aci >= 0.0

            if position == 1:
                z_revert = z_ok and zi >= 0.0
                if z_revert or ac_expired or time_stop:
                    salidas_largo[i] = True
                    position = 0
                    bars_in_pos = 0
            elif position == -1:
                z_revert = z_ok and zi <= 0.0
                if z_revert or ac_expired or time_stop:
                    salidas_corto[i] = True
                    position = 0
                    bars_in_pos = 0

    entradas_largo = pd.Series(entradas_largo, index=idx)
    salidas_largo = pd.Series(salidas_largo, index=idx)
    entradas_corto = pd.Series(entradas_corto, index=idx)
    salidas_corto = pd.Series(salidas_corto, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto