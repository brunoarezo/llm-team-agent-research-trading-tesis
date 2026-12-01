import pandas as pd
import numpy as np

PARAM_SPACE = {
    "entrada_h": (6, 18, "int"),
    "ret_n": (6, 24, "int"),
    "umbral_caida": (0.03, 0.12, "float"),
    "hold_bars": (6, 20, "int"),
    "stop_atr": (1.0, 4.0, "float"),
}


def _atr(df, n=14):
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(n, min_periods=n).mean()


def indicators(df, entrada_h, ret_n, umbral_caida, hold_bars, stop_atr):
    idx = df.index
    is_sunday = (idx.dayofweek == 6)
    is_entry_hour = (idx.hour == entrada_h)
    sunday_slot = is_sunday & is_entry_hour

    ret_window = df["close"].pct_change(ret_n)
    atr14 = _atr(df, 14)

    out = pd.DataFrame(index=idx)
    out["sunday_slot"] = sunday_slot.astype(float)
    out["ret_window"] = ret_window
    out["atr14"] = atr14
    out["umbral_caida"] = umbral_caida
    out["hold_bars"] = float(hold_bars)
    out["stop_atr"] = stop_atr
    return out


def generate_signals(df, entrada_h, ret_n, umbral_caida, hold_bars, stop_atr):
    idx = df.index
    n = len(df)

    is_sunday = (idx.dayofweek == 6)
    is_entry_hour = (idx.hour == entrada_h)
    sunday_slot = is_sunday & is_entry_hour

    ret_window = df["close"].pct_change(ret_n)
    no_cascada = ~(ret_window < -umbral_caida)

    entries = pd.Series(sunday_slot & no_cascada.fillna(False), index=idx)

    atr14 = _atr(df, 14)
    close = df["close"].values
    atr_vals = atr14.values
    entries_arr = entries.values

    exits = np.zeros(n, dtype=bool)

    hold_bars_int = int(round(hold_bars))
    in_pos = False
    entry_price = np.nan
    entry_i = -1

    for i in range(n):
        if in_pos:
            atr_i = atr_vals[i]
            stop_hit = False
            if not np.isnan(atr_i):
                stop_level = entry_price - stop_atr * atr_i
                if close[i] < stop_level:
                    stop_hit = True
            time_hit = (i - entry_i) >= hold_bars_int

            if stop_hit or time_hit:
                exits[i] = True
                in_pos = False

        if (not in_pos) and entries_arr[i]:
            in_pos = True
            entry_price = close[i]
            entry_i = i

    exits_s = pd.Series(exits, index=idx)
    return entries, exits_s