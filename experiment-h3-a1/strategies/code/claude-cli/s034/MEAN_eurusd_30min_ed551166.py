import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_barras": (3, 20, "int"),       # ventana de retorno acumulado previo y de maximo objetivo de salida
    "pct_vol": (0.70, 0.95, "float"), # percentil superior de volumen de tics exigido
    "lookback": (20, 100, "int"),     # ventana para calcular los percentiles de volumen y ratio
    "n_salida": (2, 15, "int"),       # barras maximas en posicion antes de salida por tiempo
    "pct_ratio": (0.05, 0.30, "float"),  # percentil inferior del ratio esfuerzo/resultado exigido
}


def indicators(df, n_barras, pct_vol, lookback, n_salida, pct_ratio):
    open_ = df["open"]
    high = df["high"]
    close = df["close"]
    volume = df["volume"]

    # esfuerzo (volumen de tics) vs resultado (desplazamiento neto de precio)
    tick_vol_safe = volume.replace(0, np.nan)
    ratio = (close - open_).abs() / tick_vol_safe

    def _pct_rank(arr):
        # posicion relativa (0-1) del ultimo valor de la ventana dentro de la
        # propia ventana; solo usa datos hasta la barra actual (causal).
        last = arr[-1]
        if np.isnan(last):
            return np.nan
        valid = arr[~np.isnan(arr)]
        if valid.size == 0:
            return np.nan
        return (valid <= last).mean()

    vol_pct_rank = volume.rolling(lookback, min_periods=lookback).apply(
        _pct_rank, raw=True
    )
    ratio_pct_rank = ratio.rolling(lookback, min_periods=lookback).apply(
        _pct_rank, raw=True
    )

    # retorno acumulado de las ultimas n_barras barras (incluye la barra actual)
    cum_ret = close.pct_change(periods=n_barras)

    # maximo de las n_barras barras previas a la barra actual (excluye la actual)
    prior_max = high.rolling(n_barras, min_periods=n_barras).max().shift(1)

    out = pd.DataFrame(
        {
            "ratio": ratio,
            "vol_pct_rank": vol_pct_rank,
            "ratio_pct_rank": ratio_pct_rank,
            "cum_ret": cum_ret,
            "prior_max": prior_max,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_barras, pct_vol, lookback, n_salida, pct_ratio):
    ind = indicators(df, n_barras, pct_vol, lookback, n_salida, pct_ratio)

    caida_previa = ind["cum_ret"] < 0
    volumen_alto = ind["vol_pct_rank"] >= pct_vol
    ratio_bajo = ind["ratio_pct_rank"] <= pct_ratio

    entries = (caida_previa & volumen_alto & ratio_bajo).fillna(False)

    # nivel objetivo de salida anticipada: el maximo previo a cada entrada,
    # propagado hacia adelante solo mientras dure la operacion (n_salida barras)
    target = ind["prior_max"].where(entries)
    target_ffill = target.ffill(limit=n_salida)
    salida_por_precio = (df["high"] >= target_ffill) & target_ffill.notna()

    # salida por tiempo: n_salida barras despues de cada entrada
    salida_por_tiempo = entries.shift(n_salida).fillna(False).astype(bool)

    exits = (salida_por_precio | salida_por_tiempo).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits