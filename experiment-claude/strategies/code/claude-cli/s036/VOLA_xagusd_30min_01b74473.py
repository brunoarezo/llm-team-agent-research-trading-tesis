import pandas as pd
import numpy as np

PARAM_SPACE = {
    "exp_k": (1.2, 3.0, "float"),
    "atr_n": (5, 30, "int"),
    "ma_n": (5, 40, "int"),
    "hold_bars": (3, 20, "int"),
}


def indicators(df, exp_k, atr_n, ma_n, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    # Rango verdadero (true range) de cada barra cerrada
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    # Media del rango verdadero de las atr_n barras previas (sin incluir la actual)
    avg_tr_prior = tr.rolling(atr_n).mean().shift(1)

    # Ratio de expansión de la barra actual respecto a esa media
    expansion_ratio = tr / avg_tr_prior

    # Posicion del cierre dentro del rango de la propia barra (0 = minimo, 1 = maximo)
    bar_range = high - low
    close_frac = (close - low) / bar_range.replace(0, np.nan)

    # Media movil del cierre usada como objetivo de salida
    ma_close = close.rolling(ma_n).mean()

    out = pd.DataFrame(
        {
            "true_range": tr,
            "avg_tr_prior": avg_tr_prior,
            "expansion_ratio": expansion_ratio,
            "close_frac": close_frac,
            "ma_close": ma_close,
        },
        index=df.index,
    )
    return out


def generate_signals(df, exp_k, atr_n, ma_n, hold_bars):
    ind = indicators(df, exp_k, atr_n, ma_n, hold_bars)
    close = df["close"]

    entry_condition = (ind["expansion_ratio"] > exp_k) & (ind["close_frac"] <= (1.0 / 3.0))
    entry_condition = entry_condition.fillna(False)

    ma_valid = ind["ma_close"].notna()
    exit_ma_condition = (close > ind["ma_close"]) & ma_valid

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0

    entry_cond_arr = entry_condition.to_numpy()
    exit_ma_arr = exit_ma_condition.to_numpy()

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            if exit_ma_arr[i] or bars_in_trade >= hold_bars:
                exits_arr[i] = True
                in_position = False
                bars_in_trade = 0
        else:
            if entry_cond_arr[i]:
                entries_arr[i] = True
                in_position = True
                bars_in_trade = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits