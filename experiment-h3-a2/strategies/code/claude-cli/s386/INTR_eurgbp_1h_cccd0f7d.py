import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (1, 6, "int"),
    "ultimas_n": (2, 6, "int"),
    "umbral_ret": (0.0003, 0.0020, "float"),
    "hold_bars": (2, 6, "int"),
    "take_atr": (0.5, 3.0, "float"),
}


def indicators(df, hora_entrada, ultimas_n, umbral_ret, hold_bars, take_atr):
    close = df["close"]
    volume = df["volume"]

    ret_prev = close.pct_change(ultimas_n)

    vol_sum = volume.rolling(ultimas_n).sum()
    vol_median_20d = vol_sum.rolling(20 * 24, min_periods=ultimas_n).median()

    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr14 = tr.rolling(14).mean()

    out = pd.DataFrame(index=df.index)
    out["ret_prev"] = ret_prev
    out["vol_sum"] = vol_sum
    out["vol_median_20d"] = vol_median_20d
    out["atr14"] = atr14
    out["hora"] = df.index.hour
    return out


def generate_signals(df, hora_entrada, ultimas_n, umbral_ret, hold_bars, take_atr):
    ind = indicators(df, hora_entrada, ultimas_n, umbral_ret, hold_bars, take_atr)

    hora = ind["hora"]
    ret_prev = ind["ret_prev"]
    vol_sum = ind["vol_sum"]
    vol_median_20d = ind["vol_median_20d"]
    atr14 = ind["atr14"]

    es_hora_entrada = hora == hora_entrada
    vendido = ret_prev < -umbral_ret
    libro_fino = vol_sum < vol_median_20d

    entries = es_hora_entrada & vendido & libro_fino
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_price = np.nan
    bars_in_trade = 0
    in_position = False

    close_vals = df["close"].values
    atr_vals = atr14.values
    entries_vals = entries.values

    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            current_ret = close_vals[i] - entry_price
            atr_i = atr_vals[i]
            take_profit_hit = (
                not np.isnan(atr_i) and current_ret > take_atr * atr_i
            )
            time_exit = bars_in_trade >= hold_bars

            if take_profit_hit or time_exit:
                exits_arr[i] = True
                in_position = False
                entry_price = np.nan
                bars_in_trade = 0
        else:
            if entries_vals[i]:
                in_position = True
                entry_price = close_vals[i]
                bars_in_trade = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits