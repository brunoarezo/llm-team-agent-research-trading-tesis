import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.1, 1.0, "float"),
    "hold_max": (5, 80, "int"),
    "vol_pctl": (10, 40, "int"),
}


def indicators(df_a, df_b, ventana, entry_z, exit_z, hold_max, vol_pctl):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_ratio = np.log(close_a / close_b)
    media = log_ratio.rolling(window=ventana, min_periods=ventana).mean()
    desv = log_ratio.rolling(window=ventana, min_periods=ventana).std()

    z = (log_ratio - media) / desv

    vol_rank = desv.rolling(window=ventana, min_periods=ventana).apply(
        lambda x: (x.rank(pct=True).iloc[-1]) if len(x.dropna()) > 0 else np.nan,
        raw=False,
    )

    out = pd.DataFrame(index=log_ratio.index)
    out["log_ratio"] = log_ratio
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["vol_rank"] = vol_rank
    return out


def generate_signals(df_a, df_b, ventana, entry_z, exit_z, hold_max, vol_pctl):
    ind = indicators(df_a, df_b, ventana, entry_z, exit_z, hold_max, vol_pctl)
    z = ind["z"]
    vol_rank = ind["vol_rank"]

    n = len(z)
    entradas_largo = pd.Series(False, index=z.index)
    salidas_largo = pd.Series(False, index=z.index)
    entradas_corto = pd.Series(False, index=z.index)
    salidas_corto = pd.Series(False, index=z.index)

    vol_thresh = vol_pctl / 100.0

    position = 0  # 0 = flat, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    z_vals = z.values
    vol_vals = vol_rank.values

    for i in range(n):
        zi = z_vals[i]
        vi = vol_vals[i]

        if np.isnan(zi) or np.isnan(vi):
            continue

        if position == 0:
            vol_ok = vi > vol_thresh
            if vol_ok and zi < -entry_z:
                entradas_largo.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif vol_ok and zi > entry_z:
                entradas_corto.iloc[i] = True
                position = -1
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            if position == 1:
                if abs(zi) < exit_z or bars_in_pos >= hold_max:
                    salidas_largo.iloc[i] = True
                    position = 0
                    bars_in_pos = 0
            elif position == -1:
                if abs(zi) < exit_z or bars_in_pos >= hold_max:
                    salidas_corto.iloc[i] = True
                    position = 0
                    bars_in_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto