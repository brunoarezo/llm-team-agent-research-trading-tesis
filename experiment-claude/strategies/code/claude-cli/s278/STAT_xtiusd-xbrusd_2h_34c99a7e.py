import pandas as pd
import numpy as np

PARAM_SPACE = {
    "z_window": (20, 200, "int"),
    "z_entry": (1.2, 3.0, "float"),
    "z_exit": (0.1, 1.2, "float"),
    "z_stop": (2.5, 6.0, "float"),
    "vol_pct": (50.0, 95.0, "float"),
}


def indicators(df_a, df_b, z_window, z_entry, z_exit, z_stop, vol_pct):
    close_a = df_a["close"]
    close_b = df_b["close"]

    spread = np.log(close_a) - np.log(close_b)
    media = spread.rolling(z_window, min_periods=z_window).mean()
    sigma = spread.rolling(z_window, min_periods=z_window).std()

    z = (spread - media) / sigma

    vol_umbral = sigma.rolling(250, min_periods=z_window).quantile(vol_pct / 100.0)
    vol_ok = sigma <= vol_umbral

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["sigma"] = sigma
    out["z"] = z
    out["vol_umbral"] = vol_umbral
    out["vol_ok"] = vol_ok
    return out


def generate_signals(df_a, df_b, z_window, z_entry, z_exit, z_stop, vol_pct):
    ind = indicators(df_a, df_b, z_window, z_entry, z_exit, z_stop, vol_pct)

    z_prev = ind["z"].shift(1)
    vol_ok_prev = ind["vol_ok"].shift(1)

    valido = z_prev.notna() & vol_ok_prev.notna()

    entradas_largo = valido & vol_ok_prev & (z_prev <= -z_entry)
    entradas_corto = valido & vol_ok_prev & (z_prev >= z_entry)

    salidas_largo = valido & ((z_prev >= -z_exit) | (z_prev <= -z_stop))
    salidas_corto = valido & ((z_prev <= z_exit) | (z_prev >= z_stop))

    entradas_largo = entradas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)
    salidas_largo = salidas_largo.fillna(False)
    salidas_corto = salidas_corto.fillna(False)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto