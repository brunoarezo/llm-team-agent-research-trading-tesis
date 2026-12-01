import pandas as pd
import numpy as np

PARAM_SPACE = {
    "k_purga": (1.0, 4.0, "float"),
    "atr_len": (10, 80, "int"),
    "ventana_purga": (2, 30, "int"),
    "sma_len": (50, 450, "int"),
    "trail_atr": (1.5, 7.0, "float"),
}


def indicators(df, k_purga, atr_len, ventana_purga, sma_len, trail_atr):
    close = df["close"]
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

    # ATR calculado solo con barras anteriores a la actual (shift(1) tras el rolling)
    atr_abs = tr.rolling(atr_len, min_periods=atr_len).mean().shift(1)
    atr_pct = atr_abs / prev_close

    ret = close / prev_close - 1.0
    sma = close.rolling(sma_len, min_periods=sma_len).mean()

    purge_thresh = -k_purga * atr_pct
    is_purge = (ret <= purge_thresh) & atr_pct.notna() & ret.notna()

    n = len(df)
    level_prev_arr = prev_close.values
    low_arr = low.values
    is_purge_arr = is_purge.values

    last_level = np.full(n, np.nan)
    last_low = np.full(n, np.nan)
    bars_since = np.full(n, np.nan)

    cur_level = np.nan
    cur_low = np.nan
    cur_idx = None

    for i in range(n):
        if bool(is_purge_arr[i]):
            cur_level = level_prev_arr[i]
            cur_low = low_arr[i]
            cur_idx = i
        last_level[i] = cur_level
        last_low[i] = cur_low
        bars_since[i] = (i - cur_idx) if cur_idx is not None else np.nan

    out = pd.DataFrame(
        {
            "ret": ret,
            "atr_abs": atr_abs,
            "atr_pct": atr_pct,
            "sma": sma,
            "is_purge": is_purge.astype(float),
            "last_purge_level": last_level,
            "last_purge_low": last_low,
            "bars_since_purge": bars_since,
        },
        index=df.index,
    )
    return out


def generate_signals(df, k_purga, atr_len, ventana_purga, sma_len, trail_atr):
    ind = indicators(df, k_purga, atr_len, ventana_purga, sma_len, trail_atr)

    close = df["close"].values
    sma = ind["sma"].values
    atr_abs = ind["atr_abs"].values
    last_level = ind["last_purge_level"].values
    last_low = ind["last_purge_low"].values
    bars_since = ind["bars_since_purge"].values

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    # Horizonte de seguridad interno (no afecta el rango de los parámetros libres):
    # consistente con "holds de decenas de barras" descrito en la idea.
    HOLD_MAX_BARS = 100

    in_pos = False
    entry_bar = -1
    running_max_close = -np.inf
    trade_purge_low = np.nan

    for i in range(n):
        if np.isnan(close[i]) or np.isnan(sma[i]):
            continue

        if in_pos:
            if close[i] > running_max_close:
                running_max_close = close[i]

            a = atr_abs[i]
            hit_trail = (not np.isnan(a)) and (
                close[i] < running_max_close - trail_atr * a
            )
            hit_invalid = (not np.isnan(trade_purge_low)) and (
                close[i] < trade_purge_low
            )
            hit_hold = (i - entry_bar) >= HOLD_MAX_BARS

            if hit_trail or hit_invalid or hit_hold:
                exits[i] = True
                in_pos = False
                entry_bar = -1
                running_max_close = -np.inf
                trade_purge_low = np.nan
            continue

        bs = bars_since[i]
        lvl = last_level[i]
        if (
            (not np.isnan(bs))
            and (1 <= bs <= ventana_purga)
            and (not np.isnan(lvl))
            and close[i] > lvl
            and close[i] > sma[i]
        ):
            entries[i] = True
            in_pos = True
            entry_bar = i
            running_max_close = close[i]
            trade_purge_low = last_low[i]

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s