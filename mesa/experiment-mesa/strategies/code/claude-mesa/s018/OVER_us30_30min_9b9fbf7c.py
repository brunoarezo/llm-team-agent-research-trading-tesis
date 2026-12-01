import pandas as pd
import numpy as np

PARAM_SPACE = {
    "rv_max": (0.5, 1.5, "float"),
    "h_out": (8, 16, "int"),
}


def indicators(df, rv_max, h_out):
    close = df["close"]
    log_ret = np.log(close / close.shift(1))
    rv_corta = (log_ret ** 2).rolling(window=48, min_periods=48).mean()
    rv_larga = (log_ret ** 2).rolling(window=480, min_periods=480).mean()
    rv_ratio = rv_corta / rv_larga

    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr48 = tr.rolling(window=48, min_periods=48).mean()

    out = pd.DataFrame(index=df.index)
    out["rv_corta"] = rv_corta
    out["rv_larga"] = rv_larga
    out["rv_ratio"] = rv_ratio
    out["atr48"] = atr48
    return out


def generate_signals(df, rv_max, h_out):
    close = df["close"]
    ind = indicators(df, rv_max, h_out)
    rv_ratio = ind["rv_ratio"]
    atr48 = ind["atr48"]

    idx = df.index
    n = len(idx)
    is_friday = idx.dayofweek == 4
    hour = idx.hour

    entries = pd.Series(False, index=idx)
    exits = pd.Series(False, index=idx)

    in_position = False
    entry_idx = None
    entry_price = None
    entry_atr = None
    bars_since_reopen_start = None  # posicion i de la primera barra de la sesion siguiente
    stop_level = None

    for i in range(n):
        if in_position:
            # localizar el inicio de la cuenta de barras post-reapertura
            if bars_since_reopen_start is None:
                # la primera barra tras el hueco es la primera barra de un dia distinto
                # a la de entrada, y no es la barra de las 00:00 (si lo es, se pasa a la siguiente)
                if idx[i].date() != idx[entry_idx].date():
                    if hour[i] == 0:
                        continue
                    bars_since_reopen_start = i
            if bars_since_reopen_start is not None:
                bars_elapsed = i - bars_since_reopen_start + 1
                stop_hit = close.iloc[i] < stop_level
                time_exit = bars_elapsed >= h_out
                if stop_hit or time_exit:
                    exits.iloc[i] = True
                    in_position = False
                    entry_idx = None
                    bars_since_reopen_start = None
                    stop_level = None
            continue

        if not in_position:
            if not is_friday[i]:
                continue
            if hour[i] != 23:
                continue
            ratio_val = rv_ratio.iloc[i]
            atr_val = atr48.iloc[i]
            if pd.isna(ratio_val) or pd.isna(atr_val):
                continue
            if ratio_val <= rv_max:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                entry_price = close.iloc[i]
                entry_atr = atr_val
                stop_level = entry_price - 4.0 * entry_atr
                bars_since_reopen_start = None

    return entries, exits