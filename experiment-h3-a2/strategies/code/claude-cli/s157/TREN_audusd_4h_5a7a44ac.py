import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_rapida": (10, 40, "int"),
    "n_lenta": (50, 150, "int"),
    "n_persist": (5, 20, "int"),
    "umbral_persist": (0.5, 0.9, "float"),
    "k_trailing": (1.0, 4.0, "float"),
}


def indicators(df, n_rapida, n_lenta, n_persist, umbral_persist, k_trailing):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)

    sma_rapida = close.rolling(window=n_rapida, min_periods=n_rapida).mean()
    sma_lenta = close.rolling(window=n_lenta, min_periods=n_lenta).mean()

    up_move = (close > prev_close).astype(float)
    persist_ratio = up_move.rolling(window=n_persist, min_periods=n_persist).mean()

    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr20 = true_range.rolling(window=20, min_periods=20).mean()

    out = pd.DataFrame(
        {
            "sma_rapida": sma_rapida,
            "sma_lenta": sma_lenta,
            "persist_ratio": persist_ratio,
            "atr20": atr20,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_rapida, n_lenta, n_persist, umbral_persist, k_trailing):
    ind = indicators(df, n_rapida, n_lenta, n_persist, umbral_persist, k_trailing)
    sma_rapida = ind["sma_rapida"]
    sma_lenta = ind["sma_lenta"]
    persist_ratio = ind["persist_ratio"]
    atr20 = ind["atr20"]
    close = df["close"]

    trend_up = sma_rapida > sma_lenta
    trend_down = sma_rapida < sma_lenta
    persist_ok = persist_ratio >= umbral_persist
    entry_cond = trend_up & persist_ok

    valid = (
        sma_rapida.notna()
        & sma_lenta.notna()
        & persist_ratio.notna()
        & atr20.notna()
    )

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    max_close = -np.inf

    entry_arr = entry_cond.to_numpy()
    trend_down_arr = trend_down.to_numpy()
    valid_arr = valid.to_numpy()
    close_arr = close.to_numpy()
    atr_arr = atr20.to_numpy()

    for i in range(n):
        if not in_position:
            if valid_arr[i] and entry_arr[i]:
                entries.iat[i] = True
                in_position = True
                max_close = close_arr[i]
        else:
            if close_arr[i] > max_close:
                max_close = close_arr[i]

            atr_val = atr_arr[i]
            if np.isnan(atr_val):
                trailing_hit = False
            else:
                trailing_stop = max_close - k_trailing * atr_val
                trailing_hit = close_arr[i] <= trailing_stop

            cross_down = bool(valid_arr[i]) and bool(trend_down_arr[i])

            if trailing_hit or cross_down:
                exits.iat[i] = True
                in_position = False
                max_close = -np.inf

    return entries, exits