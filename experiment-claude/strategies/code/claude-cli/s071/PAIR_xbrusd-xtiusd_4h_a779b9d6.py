import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 200, "int"),      # lookback para media/desv del spread y para el percentil de rango
    "umbral_z": (1.0, 3.0, "float"),  # |z| a partir del cual el spread se considera dislocado
    "salida_z": (0.1, 0.75, "float"), # |z| por debajo del cual se considera que el spread volvió a su ancla
    "atr_n": (5, 30, "int"),          # ventana del rango verdadero medio (ATR) usado como filtro de shock
    "hold_max": (5, 60, "int"),       # barras máximas en posición antes de forzar el cierre
}

_TOP_DECILE = 0.90  # percentil de rango conjunto por encima del cual se evita abrir posición


def _true_range(df):
    prev_close = df["close"].shift(1)
    hl = df["high"] - df["low"]
    hc = (df["high"] - prev_close).abs()
    lc = (df["low"] - prev_close).abs()
    return pd.concat([hl, hc, lc], axis=1).max(axis=1)


def _rolling_pct_rank(series, window):
    # Percentil causal: fracción de valores dentro de la ventana (pasado + presente)
    # que son <= al valor actual. No usa datos futuros.
    def _f(x):
        return np.mean(x <= x[-1])

    return series.rolling(window=window, min_periods=window).apply(_f, raw=True)


def _align(df_a, df_b):
    idx = df_a.index.intersection(df_b.index).sort_values()
    return df_a.loc[idx], df_b.loc[idx], idx


def indicators(df_a, df_b, ventana, umbral_z, salida_z, atr_n, hold_max):
    a, b, idx = _align(df_a, df_b)

    spread = a["close"] - b["close"]
    spread_mean = spread.rolling(window=ventana, min_periods=ventana).mean()
    spread_std = spread.rolling(window=ventana, min_periods=ventana).std()
    spread_std_safe = spread_std.replace(0.0, np.nan)
    z = (spread - spread_mean) / spread_std_safe

    tr_a = _true_range(a)
    tr_b = _true_range(b)
    atr_a = tr_a.rolling(window=atr_n, min_periods=atr_n).mean()
    atr_b = tr_b.rolling(window=atr_n, min_periods=atr_n).mean()
    atr_comb = (atr_a + atr_b) / 2.0

    atr_pct_rank = _rolling_pct_rank(atr_comb, ventana)
    filter_ok = (atr_pct_rank < _TOP_DECILE).astype(float)

    out = pd.DataFrame(
        {
            "spread": spread,
            "spread_mean": spread_mean,
            "spread_std": spread_std,
            "z": z,
            "atr_a": atr_a,
            "atr_b": atr_b,
            "atr_comb": atr_comb,
            "atr_pct_rank": atr_pct_rank,
            "filter_ok": filter_ok,
        },
        index=idx,
    )
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, salida_z, atr_n, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_z, salida_z, atr_n, hold_max)
    idx = ind.index
    n = len(idx)

    z = ind["z"].to_numpy()
    filt = ind["filter_ok"].fillna(0.0).to_numpy().astype(bool)

    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    state = 0  # 0 = plano, 1 = largo el spread, -1 = corto el spread
    bars_in_pos = 0

    for i in range(n):
        z_i = z[i]
        if np.isnan(z_i):
            continue

        exited_this_bar = False

        if state == 1:
            bars_in_pos += 1
            if z_i >= -salida_z or bars_in_pos >= hold_max:
                salidas_largo[i] = True
                state = 0
                bars_in_pos = 0
                exited_this_bar = True
        elif state == -1:
            bars_in_pos += 1
            if z_i <= salida_z or bars_in_pos >= hold_max:
                salidas_corto[i] = True
                state = 0
                bars_in_pos = 0
                exited_this_bar = True

        if state == 0 and not exited_this_bar and filt[i]:
            if z_i <= -umbral_z:
                entradas_largo[i] = True
                state = 1
                bars_in_pos = 0
            elif z_i >= umbral_z:
                entradas_corto[i] = True
                state = -1
                bars_in_pos = 0

    entradas_largo = pd.Series(entradas_largo, index=idx, name="entradas_largo")
    salidas_largo = pd.Series(salidas_largo, index=idx, name="salidas_largo")
    entradas_corto = pd.Series(entradas_corto, index=idx, name="entradas_corto")
    salidas_corto = pd.Series(salidas_corto, index=idx, name="salidas_corto")

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto