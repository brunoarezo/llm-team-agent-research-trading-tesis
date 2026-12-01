import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "k_barras": (1, 6, "int"),      # nro de barras finales del viernes que forman la ventana de entrada
    "n_ret": (2, 20, "int"),        # barras para el retorno acumulado reciente
    "n_perc": (20, 100, "int"),     # ventana para el percentil de rango (contraccion)
    "perc_umbral": (0.1, 0.9, "float"),  # percentil maximo de rango admitido (contraccion)
    "hold_bars": (2, 15, "int"),    # barras que se mantiene la posicion tras la entrada
}


def indicators(df, k_barras, n_ret, n_perc, perc_umbral, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    # posicion causal de la barra dentro de su dia (0 = primera barra del dia)
    day_id = df.index.floor("D")
    bars_since_day_start = df.groupby(day_id).cumcount()
    bars_per_day = 6  # 24h / 4h

    is_friday = pd.Series(df.index.dayofweek == 4, index=df.index)
    in_window = is_friday & (bars_since_day_start >= (bars_per_day - k_barras))

    # retorno acumulado de las ultimas n_ret barras (solo pasado)
    ret_n = close / close.shift(n_ret) - 1.0

    # rango medio reciente (solo pasado)
    avg_range = (high - low).rolling(n_ret, min_periods=n_ret).mean()

    # percentil causal del rango medio dentro de la ventana de n_perc barras
    def _rank_last(w):
        return (w <= w[-1]).mean()

    range_percentile = avg_range.rolling(n_perc, min_periods=n_perc).apply(
        _rank_last, raw=True
    )

    out = pd.DataFrame(index=df.index)
    out["bars_since_day_start"] = bars_since_day_start.astype(float)
    out["in_window"] = in_window.astype(float)
    out["ret_n"] = ret_n
    out["avg_range"] = avg_range
    out["range_percentile"] = range_percentile
    return out


def generate_signals(df, k_barras, n_ret, n_perc, perc_umbral, hold_bars):
    ind = indicators(
        df,
        k_barras=k_barras,
        n_ret=n_ret,
        n_perc=n_perc,
        perc_umbral=perc_umbral,
        hold_bars=hold_bars,
    )

    in_window = ind["in_window"] >= 0.5
    ret_negative = ind["ret_n"] < 0.0
    range_contracted = ind["range_percentile"] <= perc_umbral

    entries = (in_window & ret_negative & range_contracted).fillna(False).astype(bool)

    exits = entries.shift(hold_bars, fill_value=False).astype(bool)

    return entries, exits