import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.1, 1.0, "float"),
    "hold_max": (5, 60, "int"),
    "vol_pct_max": (0.70, 0.98, "float"),
}


def _spread_stats(df_a, df_b, ventana):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    spread = log_a - log_b
    media = spread.rolling(ventana, min_periods=ventana).mean()
    desv = spread.rolling(ventana, min_periods=ventana).std()
    z = (spread - media) / desv
    return spread, media, desv, z


def indicators(df_a, df_b, ventana, z_in, z_out, hold_max, vol_pct_max):
    spread, media, desv, z = _spread_stats(df_a, df_b, ventana)

    long_window = max(ventana * 3, ventana + 1)
    desv_rank = desv.rolling(long_window, min_periods=long_window).apply(
        lambda x: (x <= x[-1]).sum() / len(x), raw=True
    )

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["desv_rank"] = desv_rank
    return out


def generate_signals(df_a, df_b, ventana, z_in, z_out, hold_max, vol_pct_max):
    ind = indicators(df_a, df_b, ventana, z_in, z_out, hold_max, vol_pct_max)
    z = ind["z"]
    desv_rank = ind["desv_rank"]

    n = len(df_a)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    valid = z.notna() & desv_rank.notna()
    vol_ok = desv_rank < vol_pct_max

    position = 0  # 0 flat, 1 long spread, -1 short spread
    bars_in_pos = 0

    z_vals = z.values
    valid_vals = valid.values
    vol_ok_vals = vol_ok.values

    for i in range(n):
        if not valid_vals[i]:
            continue
        zi = z_vals[i]

        if position == 0:
            if vol_ok_vals[i] and zi < -z_in:
                entradas_largo.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif vol_ok_vals[i] and zi > z_in:
                entradas_corto.iloc[i] = True
                position = -1
                bars_in_pos = 0
        elif position == 1:
            bars_in_pos += 1
            if abs(zi) < z_out or bars_in_pos >= hold_max:
                salidas_largo.iloc[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if abs(zi) < z_out or bars_in_pos >= hold_max:
                salidas_corto.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto