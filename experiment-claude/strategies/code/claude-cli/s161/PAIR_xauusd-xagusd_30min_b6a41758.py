import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "win_long": (100, 800, "int"),
    "win_short": (10, 60, "int"),
    "z_in": (1.0, 3.0, "float"),
    "hold_max": (10, 100, "int"),
    "vol_cap": (1.0, 3.0, "float"),
}


def indicators(df_a, df_b, win_long, win_short, z_in, hold_max, vol_cap):
    # df_a = xauusd, df_b = xagusd
    close_a = df_a["close"]
    close_b = df_b["close"]

    # Ratio (en log) entre oro y plata, sobre barras cerradas.
    r = np.log(close_a) - np.log(close_b)

    # Ancla lenta: media del ratio en una ventana larga (absorbe la deriva
    # no estacionaria de meses; no se usa como umbral de entrada por si sola).
    anchor_long = r.rolling(win_long, min_periods=win_long).mean()

    # Residuo rápido frente al ancla lenta.
    resid_fast = r - anchor_long

    # Normalización del residuo por su propia dispersión reciente -> z-score.
    resid_std_short = resid_fast.rolling(win_short, min_periods=win_short).std()
    zscore = resid_fast / resid_std_short.replace(0.0, np.nan)

    # Rango verdadero (true range) de xagusd, causal (usa el close previo).
    prev_close_b = close_b.shift(1)
    tr_b = pd.concat(
        [
            df_b["high"] - df_b["low"],
            (df_b["high"] - prev_close_b).abs(),
            (df_b["low"] - prev_close_b).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr_short_b = tr_b.rolling(win_short, min_periods=win_short).mean()
    atr_median_long_b = tr_b.rolling(win_long, min_periods=win_long).median()
    vol_ratio_b = atr_short_b / atr_median_long_b.replace(0.0, np.nan)

    out = pd.DataFrame(index=df_a.index)
    out["r"] = r
    out["anchor_long"] = anchor_long
    out["resid_fast"] = resid_fast
    out["resid_std_short"] = resid_std_short
    out["zscore"] = zscore
    out["tr_xagusd"] = tr_b
    out["atr_short_xagusd"] = atr_short_b
    out["atr_median_long_xagusd"] = atr_median_long_b
    out["vol_ratio_xagusd"] = vol_ratio_b
    return out


def generate_signals(df_a, df_b, win_long, win_short, z_in, hold_max, vol_cap):
    ind = indicators(df_a, df_b, win_long, win_short, z_in, hold_max, vol_cap)

    z = ind["zscore"]
    # Comparar con NaN da False de forma nativa en pandas: sin fuga de futuro
    # y sin necesidad de tratar NaN aparte.
    vol_ok = ind["vol_ratio_xagusd"] <= vol_cap

    idx = df_a.index
    n = len(idx)

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    z_vals = z.to_numpy()
    vol_ok_vals = vol_ok.to_numpy()

    position = 0  # 0 = plano, 1 = largo el spread, -1 = corto el spread
    bars_in_pos = 0

    for i in range(n):
        zi = z_vals[i]
        z_is_nan = zi != zi  # comprobación de NaN sin depender de np.isnan en escalar object

        if position == 0:
            if not z_is_nan and vol_ok_vals[i]:
                if zi <= -z_in:
                    entries_long.iat[i] = True
                    position = 1
                    bars_in_pos = 0
                elif zi >= z_in:
                    entries_short.iat[i] = True
                    position = -1
                    bars_in_pos = 0

        elif position == 1:
            bars_in_pos += 1
            reverted = (not z_is_nan) and (zi >= 0.0)
            timed_out = bars_in_pos >= hold_max
            if reverted or timed_out:
                exits_long.iat[i] = True
                position = 0
                bars_in_pos = 0

        elif position == -1:
            bars_in_pos += 1
            reverted = (not z_is_nan) and (zi <= 0.0)
            timed_out = bars_in_pos >= hold_max
            if reverted or timed_out:
                exits_short.iat[i] = True
                position = 0
                bars_in_pos = 0

    return entries_long, exits_long, entries_short, exits_short