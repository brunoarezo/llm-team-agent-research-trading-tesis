import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_n": (5, 30, "int"),
    "lookback": (30, 200, "int"),
    "pct_low": (5.0, 30.0, "float"),
    "hold_bars": (3, 40, "int"),
    "exp_mult": (1.3, 3.0, "float"),
}


def indicators(df, vol_n, lookback, pct_low, hold_bars, exp_mult):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    bar_range = high - low
    rango_medio = bar_range.rolling(vol_n).mean()

    # percentil bajo del rango_medio sobre su propia distribución histórica,
    # calculado solo con datos pasados (rolling, sin centrar)
    umbral_pct = rango_medio.rolling(lookback).quantile(pct_low / 100.0)

    media_close = close.rolling(vol_n).mean()

    out = pd.DataFrame(index=df.index)
    out["bar_range"] = bar_range
    out["rango_medio"] = rango_medio
    out["umbral_pct"] = umbral_pct
    out["media_close"] = media_close
    out["exp_threshold"] = rango_medio * exp_mult
    return out


def generate_signals(df, vol_n, lookback, pct_low, hold_bars, exp_mult):
    ind = indicators(df, vol_n, lookback, pct_low, hold_bars, exp_mult)

    close = df["close"]
    bar_range = ind["bar_range"]
    rango_medio = ind["rango_medio"]
    umbral_pct = ind["umbral_pct"]
    media_close = ind["media_close"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    # Señal cruda de entrada: usa el valor de la barra YA CERRADA (shift(1))
    # para no operar con información de la barra en curso.
    cond_compresion = rango_medio.shift(1) < umbral_pct.shift(1)
    cond_alcista = close.shift(1) > media_close.shift(1)
    raw_entry = (cond_compresion & cond_alcista).fillna(False)

    in_position = False
    entry_bar = -1
    entry_rango_medio = np.nan

    idx = df.index
    rango_medio_vals = rango_medio.values
    bar_range_vals = bar_range.values
    raw_entry_vals = raw_entry.values

    for i in range(n):
        if not in_position:
            if raw_entry_vals[i]:
                # entra en la barra actual usando señal derivada de la barra
                # anterior ya cerrada; el rango_medio de referencia para la
                # salida por expansión es el vigente en el momento de entrada
                # (última barra cerrada antes de esta, i.e. i-1)
                ref = rango_medio_vals[i - 1] if i > 0 else np.nan
                if not np.isnan(ref):
                    entries.iloc[i] = True
                    in_position = True
                    entry_bar = i
                    entry_rango_medio = ref
        else:
            # evaluar salida usando la barra ya cerrada actual (i), que en el
            # momento de decidir para la barra i+1 ya está cerrada. Para
            # mantener coherencia con "toda condición se materializa con
            # barras ya cerradas", comprobamos la expansión de la barra
            # actual (que acaba de cerrar) y decidimos salir en esta misma
            # barra de referencia (equivalente a shift(1) en la práctica del
            # backtest, ya que exits se evalúa tras el cierre de la barra i).
            bars_since_entry = i - entry_bar
            expandio = (not np.isnan(entry_rango_medio)) and (
                bar_range_vals[i] > exp_mult * entry_rango_medio
            )
            tiempo_agotado = bars_since_entry >= hold_bars

            if expandio or tiempo_agotado:
                exits.iloc[i] = True
                in_position = False
                entry_bar = -1
                entry_rango_medio = np.nan

    return entries, exits