import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_tramo": (1, 8, "int"),        # nº de barras de 2h que definen el "tramo final" del viernes
    "k_atr": (0.5, 3.0, "float"),    # umbral de caída del tramo en múltiplos de ATR
    "atr_n": (5, 30, "int"),         # periodo del ATR
    "vol_mult": (0.2, 1.8, "float"), # filtro anti-liquidación: volumen de tics < vol_mult * media100
    "hold_bars": (1, 12, "int"),     # nº de barras tras la reapertura antes del cierre forzoso
}


def indicators(df, n_tramo, k_atr, atr_n, vol_mult, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    # Caída del tramo final: solo compara la barra actual con n_tramo barras
    # atrás (información ya materializada), nunca hacia adelante.
    price_drop = close.shift(n_tramo) - close
    tramo_return = close / close.shift(n_tramo) - 1.0

    vol_avg100 = volume.rolling(100, min_periods=100).mean()
    vol_ratio = volume / vol_avg100

    # "Última barra del viernes": se define por atributos propios de la barra
    # (día de la semana y hora), no por comparación con la barra siguiente.
    # Esto es 100% causal: en el instante en que esta barra cierra ya
    # conocemos su propio timestamp.
    is_friday_late = pd.Series(
        (df.index.dayofweek == 4) & (df.index.hour >= 20), index=df.index
    )

    # Último cierre conocido de un jueves, propagado solo hacia adelante
    # (ffill, nunca bfill) -> no usa información futura.
    thursday_close = close.where(df.index.dayofweek == 3).ffill()

    out = pd.DataFrame(
        {
            "atr": atr,
            "price_drop": price_drop,
            "tramo_return": tramo_return,
            "vol_ratio": vol_ratio,
            "is_friday_late": is_friday_late.astype(float),
            "thursday_close": thursday_close,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_tramo, k_atr, atr_n, vol_mult, hold_bars):
    ind = indicators(df, n_tramo, k_atr, atr_n, vol_mult, hold_bars)
    close = df["close"]

    is_friday_late = ind["is_friday_late"] > 0.5
    drop_significant = ind["price_drop"] > (k_atr * ind["atr"])
    not_liquidation = ind["vol_ratio"] < vol_mult
    has_history = ind["atr"].notna() & ind["vol_ratio"].notna()

    condition = is_friday_late & drop_significant & not_liquidation & has_history
    condition = condition.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_since_entry = 0
    thursday_close_at_entry = np.nan

    cond_vals = condition.values
    close_vals = close.values
    thu_vals = ind["thursday_close"].values

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_since_entry += 1
            recovered = (
                not math.isnan(thursday_close_at_entry)
                and close_vals[i] >= thursday_close_at_entry
            )
            forced = bars_since_entry >= hold_bars
            if recovered or forced:
                exits_arr[i] = True
                in_position = False
                thursday_close_at_entry = np.nan
        else:
            if cond_vals[i]:
                entries_arr[i] = True
                in_position = True
                bars_since_entry = 0
                thursday_close_at_entry = thu_vals[i]

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits