import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_caida": (3, 15, "int"),
    "k_atr": (0.5, 3.0, "float"),
    "mult_tics": (1.0, 3.0, "float"),
    "hold_max": (3, 20, "int"),
    "stop_mult": (0.2, 1.2, "float"),
}


def indicators(df, n_caida, k_atr, mult_tics, hold_max, stop_mult):
    close = df["close"]
    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr20 = tr.rolling(20, min_periods=20).mean()

    # retorno acumulado (en precio) de las ultimas n_caida barras, ya cerradas
    price_drop = close - close.shift(n_caida)

    # expansion de volumen de tics en la ventana de caida frente a su propia media historica
    vol_sum_n = volume.rolling(n_caida, min_periods=n_caida).sum()
    vol_avg_baseline = vol_sum_n.rolling(50, min_periods=50).mean()

    # maximo del tramo de caida (referencia de objetivo de salida)
    drop_window_high = high.rolling(n_caida, min_periods=n_caida).max()

    rng = (high - low).replace(0.0, np.nan)
    close_pos_in_range = (close - low) / rng
    bullish_close = close - open_

    out = pd.DataFrame(index=df.index)
    out["atr20"] = atr20
    out["price_drop"] = price_drop
    out["drop_threshold"] = -k_atr * atr20
    out["vol_sum_n"] = vol_sum_n
    out["vol_avg_baseline"] = vol_avg_baseline
    out["vol_expansion_ratio"] = vol_sum_n / vol_avg_baseline
    out["drop_window_high"] = drop_window_high
    out["close_pos_in_range"] = close_pos_in_range
    out["bullish_close"] = bullish_close
    return out


def generate_signals(df, n_caida, k_atr, mult_tics, hold_max, stop_mult):
    close = df["close"]
    open_ = df["open"]
    high = df["high"]
    low = df["low"]

    ind = indicators(df, n_caida, k_atr, mult_tics, hold_max, stop_mult)

    drop_cond = ind["price_drop"] < ind["drop_threshold"]
    vol_cond = ind["vol_sum_n"] > (mult_tics * ind["vol_avg_baseline"])
    range_cond = close > (low + 0.66 * (high - low))
    bullish_cond = ind["bullish_close"] > 0

    entry_cond = (drop_cond & vol_cond & range_cond & bullish_cond).fillna(False)

    # la entrada ocurre en la apertura de la barra SIGUIENTE a la barra que
    # confirma la senal (todas las condiciones se evaluan sobre barras cerradas)
    entries_candidate = entry_cond.shift(1).fillna(False)

    drop_window_high = ind["drop_window_high"]
    atr20 = ind["atr20"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0
    target = np.nan
    stop = np.nan

    close_vals = close.values
    entries_candidate_vals = entries_candidate.values
    drop_window_high_vals = drop_window_high.values
    atr20_vals = atr20.values
    low_vals = low.values

    for i in range(n):
        if in_position:
            bars_held += 1
            c = close_vals[i]
            should_exit = False
            if not math.isnan(target) and c > target:
                should_exit = True
            elif bars_held >= hold_max:
                should_exit = True
            elif not math.isnan(stop) and c < stop:
                should_exit = True
            if should_exit:
                exits.iloc[i] = True
                in_position = False
                target = np.nan
                stop = np.nan
                bars_held = 0

        if (not in_position) and entries_candidate_vals[i]:
            ref = i - 1
            if ref >= 0 and not math.isnan(drop_window_high_vals[ref]) and not math.isnan(atr20_vals[ref]):
                in_position = True
                bars_held = 0
                target = drop_window_high_vals[ref]
                entry_low = low_vals[i]
                stop = entry_low - stop_mult * atr20_vals[ref]
                entries.iloc[i] = True

    return entries, exits