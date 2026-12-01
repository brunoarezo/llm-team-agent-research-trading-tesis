import pandas as pd
import numpy as np

PARAM_SPACE = {
    "imp_atr": (3.0, 9.0, "float"),
    "trail_atr": (2.5, 9.0, "float"),
    "hold_max": (8, 70, "int"),
}

_K_SET = (6, 10, 16, 24)
_ATR_LEN = 20
_SMA_LEN = 200
_STOP_ATR = 2.0


def _subserie_mask(df):
    return df.index.hour != 0


def _atr(high, low, close, length):
    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(length, min_periods=length).mean()


def indicators(df, imp_atr, trail_atr, hold_max):
    mask = _subserie_mask(df)

    close_sub = df["close"].where(mask)
    high_sub = df["high"].where(mask)
    low_sub = df["low"].where(mask)

    close_s = close_sub.dropna()
    high_s = high_sub.dropna()
    low_s = low_sub.dropna()

    atr_s = _atr(high_s, low_s, close_s, _ATR_LEN)
    sma_s = close_s.rolling(_SMA_LEN, min_periods=_SMA_LEN).mean()

    out = pd.DataFrame(index=df.index)
    out["close_sub"] = close_sub
    out["atr_sub"] = atr_s.reindex(df.index)
    out["sma_sub"] = sma_s.reindex(df.index)

    for k in _K_SET:
        atr_prev_k = atr_s.shift(k).reindex(df.index)
        close_now = close_s.reindex(df.index)
        close_prev_k = close_s.shift(k).reindex(df.index)
        impulso = close_now - close_prev_k
        out[f"impulso_{k}"] = impulso
        out[f"atr_prev_{k}"] = atr_prev_k
        out[f"ratio_{k}"] = impulso / atr_prev_k

    out["max_ratio"] = out[[f"ratio_{k}" for k in _K_SET]].max(axis=1)
    out["trend_filter"] = out["close_sub"] > out["sma_sub"]
    out["is_sub"] = mask

    return out


def generate_signals(df, imp_atr, trail_atr, hold_max):
    n = len(df)
    ind = indicators(df, imp_atr, trail_atr, hold_max)

    is_sub = ind["is_sub"].to_numpy()
    close_sub = ind["close_sub"].to_numpy()
    max_ratio = ind["max_ratio"].to_numpy()
    trend_filter = ind["trend_filter"].to_numpy()
    atr_sub = ind["atr_sub"].to_numpy()
    close_all = df["close"].to_numpy()

    entry_cond_raw = (max_ratio >= imp_atr) & trend_filter & is_sub
    entry_cond_raw = np.where(np.isnan(max_ratio), False, entry_cond_raw)

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_price = np.nan
    A = np.nan
    M = np.nan
    bars_held = 0

    for t in range(n):
        if not is_sub[t]:
            continue

        if in_position:
            cur_close = close_all[t]
            if not np.isnan(cur_close):
                if np.isnan(M) or cur_close > M:
                    M = cur_close
                bars_held += 1

            exit_signal = False
            if not np.isnan(A):
                if not np.isnan(M) and cur_close <= M - trail_atr * A:
                    exit_signal = True
                if cur_close <= entry_price - _STOP_ATR * A:
                    exit_signal = True
            if bars_held >= hold_max:
                exit_signal = True

            if exit_signal:
                exits[t] = True
                in_position = False
                entry_price = np.nan
                A = np.nan
                M = np.nan
                bars_held = 0
        else:
            if entry_cond_raw[t]:
                entries[t] = True
                in_position = True
                entry_price = close_all[t]
                A = atr_sub[t]
                M = close_all[t]
                bars_held = 0

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s