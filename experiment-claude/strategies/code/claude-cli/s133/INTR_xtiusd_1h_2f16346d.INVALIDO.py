import pandas as pd
import numpy as np

# Constantes fijas (no son parámetros libres, no participan de la optimización):
# - EURO_OPEN_HOUR: hora de servidor en la que abre el tramo europeo. Es una
#   posición fija dentro del día, no un parámetro a ajustar.
# - VOL_MAX: múltiplo máximo de la mediana de ATR(200) por encima del cual se
#   considera régimen de shock de oferta y se bloquea la entrada.
EURO_OPEN_HOUR = 8
VOL_MAX = 2.5

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "k_desv": (0.5, 3.0, "float"),
    "trend_n": (20, 300, "int"),
    "hold_bars": (2, 20, "int"),
    "stop_atr": (0.5, 3.0, "float"),
}


def indicators(df, atr_n, k_desv, trend_n, hold_bars, stop_atr):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]
    prev_close = close.shift(1)

    true_range = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = true_range.rolling(atr_n, min_periods=atr_n).mean()
    # ATR de referencia (barras previas) para no medir el shock de la barra
    # contra un ATR que la propia barra infla.
    atr_ref = atr.shift(1)

    # Retorno absoluto (en precio) de la barra, para compararlo en las mismas
    # unidades que el ATR.
    bar_return = close - open_

    sma_trend = close.rolling(trend_n, min_periods=trend_n).mean()
    atr_median200 = atr.rolling(200, min_periods=50).median()

    is_euro_open = pd.Series(
        (df.index.hour == EURO_OPEN_HOUR).astype(float), index=df.index
    )

    out = pd.DataFrame(
        {
            "true_range": true_range,
            "atr": atr,
            "atr_ref": atr_ref,
            "bar_return": bar_return,
            "sma_trend": sma_trend,
            "atr_median200": atr_median200,
            "is_euro_open": is_euro_open,
        },
        index=df.index,
    )
    return out


def generate_signals(df, atr_n, k_desv, trend_n, hold_bars, stop_atr):
    ind = indicators(df, atr_n, k_desv, trend_n, hold_bars, stop_atr)

    close = df["close"]
    low = df["low"]

    is_euro_open = ind["is_euro_open"].fillna(0.0) > 0.5

    # (a) sobrerreacción bajista: la barra cae más de k_desv * ATR (previo)
    cond_a = (ind["bar_return"] < (-k_desv * ind["atr_ref"])).fillna(False)

    # (b) deriva de medio plazo intacta: cierre por encima de la SMA de fondo
    cond_b = (close > ind["sma_trend"]).fillna(False)

    # (c) no es un régimen de shock de volatilidad extrema
    cond_c = (ind["atr"] <= (VOL_MAX * ind["atr_median200"])).fillna(False)

    candidate = is_euro_open & cond_a & cond_b & cond_c

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close_vals = close.values
    low_vals = low.values
    atr_vals = ind["atr"].values
    cand_vals = candidate.values

    in_position = False
    entry_i = -1
    entry_low = np.nan
    entry_atr = np.nan

    for i in range(n):
        if in_position:
            bars_held = i - entry_i
            stop_level = entry_low - stop_atr * entry_atr
            if not np.isnan(stop_level) and close_vals[i] < stop_level:
                exits.iloc[i] = True
                in_position = False
            elif bars_held >= hold_bars:
                exits.iloc[i] = True
                in_position = False
        else:
            if cand_vals[i]:
                entries.iloc[i] = True
                in_position = True
                entry_i = i
                entry_low = low_vals[i]
                entry_atr = atr_vals[i]

    return entries, exits