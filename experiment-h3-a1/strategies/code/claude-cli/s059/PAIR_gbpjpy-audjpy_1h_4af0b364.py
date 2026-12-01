import numpy as np
import pandas as pd

PARAM_SPACE = {
    "z_n": (20, 200, "int"),          # ventana para media/desvio del spread (barras 1h)
    "z_in": (1.0, 3.0, "float"),      # umbral de z-score para entrar
    "z_out": (0.0, 1.5, "float"),     # umbral de z-score para salir (reversion a la media)
    "vol_max": (1.0, 5.0, "float"),   # tope de vol realizada del spread vs su mediana de 250 barras
    "hold_max": (5, 200, "int"),      # barras maximas en posicion
}


def indicators(df_a, df_b, z_n, z_in, z_out, vol_max, hold_max):
    # df_a = gbpjpy, df_b = audjpy
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    spread = log_a - log_b
    spread_mean = spread.rolling(z_n, min_periods=z_n).mean()
    spread_std = spread.rolling(z_n, min_periods=z_n).std()

    safe_std = spread_std.replace(0.0, np.nan)
    zscore = (spread - spread_mean) / safe_std

    # volatilidad realizada del spread, ventana derivada de z_n (mitad, minimo 10 barras)
    vol_n = max(10, z_n // 2)
    spread_ret = spread.diff()
    vol_real = spread_ret.rolling(vol_n, min_periods=vol_n).std()
    vol_median = vol_real.rolling(250, min_periods=vol_n).median()

    vol_ok = vol_real <= (vol_max * vol_median)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["spread_mean"] = spread_mean
    out["spread_std"] = spread_std
    out["zscore"] = zscore
    out["vol_real"] = vol_real
    out["vol_median"] = vol_median
    out["vol_ok"] = vol_ok
    return out


def generate_signals(df_a, df_b, z_n, z_in, z_out, vol_max, hold_max):
    ind = indicators(df_a, df_b, z_n, z_in, z_out, vol_max, hold_max)
    zscore = ind["zscore"]
    vol_ok = ind["vol_ok"].fillna(False)

    idx = df_a.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = zscore.to_numpy()
    ok_vals = vol_ok.to_numpy()

    position = 0  # 0 = flat, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    for i in range(n):
        zi = z_vals[i]
        if np.isnan(zi):
            continue
        ok = bool(ok_vals[i])

        if position == 0:
            if ok and zi <= -z_in:
                entradas_largo.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif ok and zi >= z_in:
                entradas_corto.iloc[i] = True
                position = -1
                bars_in_pos = 0

        elif position == 1:
            bars_in_pos += 1
            if zi >= -z_out or bars_in_pos >= hold_max:
                salidas_largo.iloc[i] = True
                position = 0
                bars_in_pos = 0

        elif position == -1:
            bars_in_pos += 1
            if zi <= z_out or bars_in_pos >= hold_max:
                salidas_corto.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto