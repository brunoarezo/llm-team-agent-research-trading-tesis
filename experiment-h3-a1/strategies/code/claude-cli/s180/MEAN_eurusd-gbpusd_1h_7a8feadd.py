import numpy as np
import pandas as pd

# Constantes fijas del régimen (no son parámetros libres: ATR(14) y su
# mediana en 100 barras son elecciones de diseño del filtro, no perillas
# de optimización; el umbral de expansión aceptado queda fijo en 1.4x
# la mediana, que es lo que separa "rango normal" de "rango expandido").
ATR_PERIOD = 14
MEDIAN_WINDOW = 100
RANGO_MAX = 1.4

PARAM_SPACE = {
    "n": (1, 20, "int"),
    "lookback": (20, 200, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.1, 1.5, "float"),
    "hold_max": (10, 300, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    a = df["high"] - df["low"]
    b = (df["high"] - prev_close).abs()
    c = (df["low"] - prev_close).abs()
    return pd.concat([a, b, c], axis=1).max(axis=1)


def indicators(df_a, df_b, n, lookback, entry_z, exit_z, hold_max):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    r_e = log_a - log_a.shift(n)
    r_g = log_b - log_b.shift(n)
    d = r_e - r_g

    d_mean = d.rolling(lookback, min_periods=lookback).mean()
    d_std = d.rolling(lookback, min_periods=lookback).std(ddof=0)
    z = (d - d_mean) / d_std.replace(0.0, np.nan)

    tr_a = _true_range(df_a)
    atr_a = tr_a.rolling(ATR_PERIOD, min_periods=ATR_PERIOD).mean()
    atr_a_med = atr_a.rolling(MEDIAN_WINDOW, min_periods=MEDIAN_WINDOW).median()
    rango_a = atr_a / atr_a_med.replace(0.0, np.nan)

    tr_b = _true_range(df_b)
    atr_b = tr_b.rolling(ATR_PERIOD, min_periods=ATR_PERIOD).mean()
    atr_b_med = atr_b.rolling(MEDIAN_WINDOW, min_periods=MEDIAN_WINDOW).median()
    rango_b = atr_b / atr_b_med.replace(0.0, np.nan)

    rango_rel = (rango_a + rango_b) / 2.0

    out = pd.DataFrame(index=df_a.index)
    out["r_e"] = r_e
    out["r_g"] = r_g
    out["d"] = d
    out["d_mean"] = d_mean
    out["d_std"] = d_std
    out["z"] = z
    out["atr_a"] = atr_a
    out["atr_a_med"] = atr_a_med
    out["rango_a"] = rango_a
    out["atr_b"] = atr_b
    out["atr_b_med"] = atr_b_med
    out["rango_b"] = rango_b
    out["rango_rel"] = rango_rel
    return out


def generate_signals(df_a, df_b, n, lookback, entry_z, exit_z, hold_max):
    ind = indicators(df_a, df_b, n, lookback, entry_z, exit_z, hold_max)
    z = ind["z"]
    filtro = ind["rango_rel"] < RANGO_MAX

    index = df_a.index
    entradas_largo = pd.Series(False, index=index)
    salidas_largo = pd.Series(False, index=index)
    entradas_corto = pd.Series(False, index=index)
    salidas_corto = pd.Series(False, index=index)

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    for i in range(len(index)):
        zi = z.iloc[i]
        fi = filtro.iloc[i]

        if position == 0:
            if pd.isna(zi) or pd.isna(fi):
                continue
            if fi and zi < -entry_z:
                entradas_largo.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif fi and zi > entry_z:
                entradas_corto.iloc[i] = True
                position = -1
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            exit_now = bars_in_pos >= hold_max
            if not pd.isna(zi) and abs(zi) < exit_z:
                exit_now = True

            if exit_now:
                if position == 1:
                    salidas_largo.iloc[i] = True
                else:
                    salidas_corto.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto