import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_caida": (3, 15, "int"),
    "n_base": (5, 40, "int"),
    "umbral_ret": (0.01, 0.08, "float"),
    "n_tendencia": (20, 100, "int"),
    "hold_max": (3, 30, "int"),
}


def indicators(df, n_caida, n_base, umbral_ret, n_tendencia, hold_max):
    close = df["close"]
    high = df["high"]
    volume = df["volume"]

    ret_caida = close.pct_change(periods=n_caida)
    vol_mean_caida = volume.rolling(window=n_caida).mean()
    vol_mean_base = volume.shift(n_caida).rolling(window=n_base).mean()
    sma_tendencia = close.rolling(window=n_tendencia).mean()
    high_max_caida = high.rolling(window=n_caida).max()

    out = pd.DataFrame(index=df.index)
    out["ret_caida"] = ret_caida
    out["vol_mean_caida"] = vol_mean_caida
    out["vol_mean_base"] = vol_mean_base
    out["sma_tendencia"] = sma_tendencia
    out["high_max_caida"] = high_max_caida
    out["contraccion_actividad"] = vol_mean_caida < vol_mean_base
    out["tendencia_alcista"] = close > sma_tendencia
    out["caida_umbral"] = ret_caida < -umbral_ret
    return out


def generate_signals(df, n_caida, n_base, umbral_ret, n_tendencia, hold_max):
    ind = indicators(df, n_caida, n_base, umbral_ret, n_tendencia, hold_max)
    close = df["close"]

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    ret_caida = ind["ret_caida"].to_numpy()
    contraccion = ind["contraccion_actividad"].to_numpy()
    tendencia = ind["tendencia_alcista"].to_numpy()
    high_max_caida = ind["high_max_caida"].to_numpy()
    close_vals = close.to_numpy()

    warmup = max(n_caida + n_base, n_tendencia)

    en_posicion = False
    umbral_salida = np.nan
    barras_en_posicion = 0

    n = len(df)
    for i in range(n):
        if i < warmup:
            continue

        if not en_posicion:
            condicion_entrada = (
                not np.isnan(ret_caida[i])
                and not np.isnan(high_max_caida[i])
                and ret_caida[i] < -umbral_ret
                and bool(contraccion[i])
                and bool(tendencia[i])
            )
            if condicion_entrada:
                entries.iat[i] = True
                en_posicion = True
                umbral_salida = high_max_caida[i]
                barras_en_posicion = 0
        else:
            barras_en_posicion += 1
            salida = (close_vals[i] > umbral_salida) or (barras_en_posicion >= hold_max)
            if salida:
                exits.iat[i] = True
                en_posicion = False
                umbral_salida = np.nan
                barras_en_posicion = 0

    return entries, exits