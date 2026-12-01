import numpy as np
import pandas as pd

PARAM_SPACE = {
    "atr_n": (7, 30, "int"),
    "comp_pct": (10.0, 40.0, "float"),
    "donch_n": (10, 60, "int"),
    "stop_atr": (1.0, 4.0, "float"),
}


def indicators(df, atr_n, comp_pct, donch_n, stop_atr):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    def _pct_rank_last(x):
        last = x[-1]
        return float((x <= last).sum()) / len(x)

    # Percentil del ATR actual dentro de las ultimas 250 barras (ventana causal,
    # incluye la barra actual y hacia atras, nunca hacia adelante).
    atr_pctrank = atr.rolling(250, min_periods=atr_n).apply(_pct_rank_last, raw=True)

    # Margen de compresion: negativo cuando el ATR esta por debajo del percentil
    # objetivo (comp_pct), es decir, rango comprimido.
    comp_margin = (atr_pctrank * 100.0) - comp_pct

    # Canal de Donchian construido solo con barras previas (shift(1) mira hacia
    # atras, no hacia adelante).
    donch_high = high.shift(1).rolling(donch_n, min_periods=donch_n).max()
    donch_low = low.shift(1).rolling(donch_n, min_periods=donch_n).min()

    # Distancia del stop de salida, en unidades de precio.
    atr_stop_dist = atr * stop_atr

    out = pd.DataFrame(
        {
            "atr": atr,
            "atr_pctrank": atr_pctrank,
            "comp_margin": comp_margin,
            "donch_high": donch_high,
            "donch_low": donch_low,
            "atr_stop_dist": atr_stop_dist,
        },
        index=df.index,
    )
    return out


def generate_signals(df, atr_n, comp_pct, donch_n, stop_atr):
    ind = indicators(df, atr_n, comp_pct, donch_n, stop_atr)

    close = df["close"]
    high = df["high"]

    compressed = ind["comp_margin"] < 0.0
    breakout_up = close > ind["donch_high"]
    breakdown = close < ind["donch_low"]

    raw_entry = (compressed & breakout_up).fillna(False)
    breakdown = breakdown.fillna(False)

    atr_stop_dist = ind["atr_stop_dist"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    raw_entry_vals = raw_entry.values
    breakdown_vals = breakdown.values
    close_vals = close.values
    high_vals = high.values
    atr_stop_vals = atr_stop_dist.values

    in_position = False
    peak = -np.inf

    # Bucle secuencial: solo usa datos de la barra actual y anteriores,
    # necesario porque el stop de salida se referencia al maximo alcanzado
    # DESDE la entrada (estado dependiente de la posicion, no vectorizable
    # sin mirar al futuro).
    for i in range(n):
        if in_position:
            if high_vals[i] > peak:
                peak = high_vals[i]

            stop_dist = atr_stop_vals[i]
            hit_stop = (not np.isnan(stop_dist)) and (close_vals[i] < peak - stop_dist)
            hit_donch = bool(breakdown_vals[i])

            if hit_stop or hit_donch:
                exits.iloc[i] = True
                in_position = False
                peak = -np.inf
        else:
            if bool(raw_entry_vals[i]):
                entries.iloc[i] = True
                in_position = True
                peak = high_vals[i]

    return entries, exits