import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_cierres": (2, 8, "int"),        # nro de barras consecutivas cerrando en el tercio bajo del rango
    "k": (0.3, 3.0, "float"),          # multiplo de ATR que debe caer el retorno acumulado
    "atr_n": (5, 30, "int"),           # ventana para ATR y para la media de salida
    "hold_max": (3, 30, "int"),        # barras máximas en posición antes de salir por tiempo
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr


def indicators(df, n_cierres, k, atr_n, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    bar_range = (high - low).replace(0, np.nan)
    close_pos = (close - low) / bar_range
    close_pos = close_pos.fillna(0.5)  # barra sin rango: neutral

    lower_third = close_pos <= (1.0 / 3.0)
    count_lower_third = lower_third.rolling(n_cierres, min_periods=n_cierres).sum()
    all_lower_third = count_lower_third >= n_cierres

    tr = _true_range(df)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    cum_return = close - close.shift(n_cierres)
    cum_return_norm = cum_return / atr.replace(0, np.nan)

    ma_close = close.rolling(atr_n, min_periods=atr_n).mean()

    not_at_low = close > low

    out = pd.DataFrame(
        {
            "close_pos": close_pos,
            "count_lower_third": count_lower_third,
            "all_lower_third": all_lower_third.astype(float),
            "atr": atr,
            "cum_return": cum_return,
            "cum_return_norm": cum_return_norm,
            "ma_close": ma_close,
            "not_at_low": not_at_low.astype(float),
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_cierres, k, atr_n, hold_max):
    ind = indicators(df, n_cierres, k, atr_n, hold_max)
    close = df["close"]

    entry_cond = (
        (ind["all_lower_third"] > 0.5)
        & (ind["cum_return_norm"] < -k)
        & (ind["not_at_low"] > 0.5)
        & ind["cum_return_norm"].notna()
        & ind["ma_close"].notna()
    )

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0

    entry_arr = entry_cond.values
    close_arr = close.values
    ma_arr = ind["ma_close"].values
    n = len(df)

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if not in_position:
            if entry_arr[i]:
                entries_arr[i] = True
                in_position = True
                bars_in_trade = 0
        else:
            bars_in_trade += 1
            ma_val = ma_arr[i]
            exit_by_mean = (not math.isnan(ma_val)) and (close_arr[i] > ma_val)
            exit_by_time = bars_in_trade >= hold_max
            if exit_by_mean or exit_by_time:
                exits_arr[i] = True
                in_position = False
                bars_in_trade = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits