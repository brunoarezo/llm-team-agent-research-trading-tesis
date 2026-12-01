import numpy as np
import pandas as pd

PARAM_SPACE = {
    "k": (0.4, 2.2, "float"),
    "h": (3, 16, "int"),
    "m": (0.7, 3.0, "float"),
    "atr_period": (40, 200, "int"),
    "vol_percentile": (75, 98, "float"),
}


def _session_mask(index):
    hour = index.hour
    return (hour >= 21) | (hour < 6)


def indicators(df, k, h, m, atr_period, vol_percentile):
    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    close = df["close"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low).abs(),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    session_mask = pd.Series(_session_mask(df.index), index=df.index)

    # ATR calculado solo con el rango verdadero de barras de la franja de
    # baja liquidez (21:00-06:00 UTC), causal: dropna preserva el orden
    # cronológico, el rolling solo ve observaciones pasadas de esa serie,
    # y el ffill posterior solo arrastra hacia adelante el último valor
    # ya conocido (nunca datos futuros).
    session_tr = tr.where(session_mask)
    atr_session_raw = session_tr.dropna().rolling(
        window=atr_period, min_periods=atr_period
    ).mean()
    atr_session = atr_session_raw.reindex(df.index).ffill()

    close_open_diff = close - open_
    bar_range = (high - low).replace(0.0, np.nan)
    range_position = (close - low) / bar_range
    range_position = range_position.fillna(0.5)

    returns = close.pct_change()
    realized_vol = returns.rolling(window=atr_period, min_periods=atr_period).std()
    vol_window = int(atr_period) * 5
    vol_threshold = realized_vol.rolling(
        window=vol_window, min_periods=atr_period
    ).quantile(vol_percentile / 100.0)

    out = pd.DataFrame(index=df.index)
    out["session_mask"] = session_mask.astype(float)
    out["true_range"] = tr
    out["atr_session"] = atr_session
    out["close_open_diff"] = close_open_diff
    out["range_position"] = range_position
    out["realized_vol"] = realized_vol
    out["vol_threshold"] = vol_threshold
    return out


def generate_signals(df, k, h, m, atr_period, vol_percentile):
    ind = indicators(df, k, h, m, atr_period, vol_percentile)

    session_mask = ind["session_mask"] > 0.5
    atr_session = ind["atr_session"]
    close_open_diff = ind["close_open_diff"]
    range_position = ind["range_position"]
    realized_vol = ind["realized_vol"]
    vol_threshold = ind["vol_threshold"]

    regime_ok = realized_vol.notna() & vol_threshold.notna() & (realized_vol <= vol_threshold)
    atr_ok = atr_session.notna() & (atr_session > 0)

    cheap_long = (
        session_mask
        & atr_ok
        & regime_ok
        & (close_open_diff < -k * atr_session)
        & (range_position < 0.33)
    )

    opens = df["open"].to_numpy()
    closes = df["close"].to_numpy()
    atr_arr = atr_session.to_numpy()
    cheap_arr = cheap_long.to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1
    entry_open = np.nan
    entry_close = np.nan
    entry_atr = np.nan

    for i in range(n):
        if in_position:
            bars_since = i - entry_idx
            recovered = closes[i] >= entry_open
            stop_hit = closes[i] <= entry_close - m * entry_atr
            timeout = bars_since >= h

            if recovered or stop_hit or timeout:
                exits[i] = True
                in_position = False
        else:
            if cheap_arr[i]:
                entries[i] = True
                in_position = True
                entry_idx = i
                entry_open = opens[i]
                entry_close = closes[i]
                entry_atr = atr_arr[i]

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits