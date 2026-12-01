import pandas as pd
import numpy as np

PARAM_SPACE = {
    "drop_pct": (1.0, 1.9, "float"),
    "hold_bars": (3, 6, "int"),
}

BROKER_ENTRY_HOUR = 8
BROKER_UNTRADABLE_HOUR = 0
BARS_PER_CYCLE = 6  # 6 barras de 4h = 24h = un ciclo de contado japones


def indicators(df, drop_pct, hold_bars):
    close = df["close"]

    hours = pd.Series(df.index.hour, index=df.index)
    is_hour8 = hours == BROKER_ENTRY_HOUR
    is_hour0 = hours == BROKER_UNTRADABLE_HOUR

    ref_close = close.shift(BARS_PER_CYCLE)
    r24 = close / ref_close - 1.0

    threshold = -drop_pct / 100.0
    drop_signal = r24 <= threshold

    out = pd.DataFrame(index=df.index)
    out["close"] = close
    out["ref_close"] = ref_close
    out["r24"] = r24
    out["is_hour8"] = is_hour8.astype(float)
    out["is_hour0"] = is_hour0.astype(float)
    out["drop_signal"] = drop_signal.astype(float)
    out["threshold"] = threshold
    out["hold_bars"] = float(hold_bars)

    return out


def generate_signals(df, drop_pct, hold_bars):
    close = df["close"]
    n = len(df)

    hours = pd.Series(df.index.hour, index=df.index)
    is_hour8 = (hours == BROKER_ENTRY_HOUR).to_numpy()
    is_hour0 = (hours == BROKER_UNTRADABLE_HOUR).to_numpy()

    ref_close = close.shift(BARS_PER_CYCLE)

    close_arr = close.to_numpy()
    ref_close_arr = ref_close.to_numpy()

    threshold = -drop_pct / 100.0
    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    entry_target = np.nan
    hold_count = 0
    hold_bars_int = int(round(hold_bars))

    for i in range(n):
        if in_position:
            if not is_hour0[i]:
                hold_count += 1
                reverted = (not np.isnan(entry_target)) and (close_arr[i] >= entry_target)
                hold_exhausted = hold_count >= hold_bars_int
                if reverted or hold_exhausted:
                    exits_arr[i] = True
                    in_position = False
                    entry_target = np.nan
                    hold_count = 0
        else:
            if is_hour8[i]:
                rc = ref_close_arr[i]
                if not np.isnan(rc) and rc != 0.0:
                    r24_i = close_arr[i] / rc - 1.0
                    if r24_i <= threshold:
                        entries_arr[i] = True
                        in_position = True
                        entry_target = rc
                        hold_count = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits