import pandas as pd
import numpy as np

RELEASE_DOW = 2          # miercoles: dia habitual de publicacion semanal de inventarios de crudo (EIA)
WINDOW_BARS_LIMIT = 6     # barras adicionales tras la barra de release_hour (15min -> ventana ~1h45)

PARAM_SPACE = {
    "release_hour": (10, 18, "int"),
    "drop_mult": (0.5, 3.0, "float"),
    "atr_len": (10, 60, "int"),
    "take_profit_mult": (0.25, 2.0, "float"),
    "max_hold_bars": (2, 24, "int"),
}


def indicators(df, release_hour, drop_mult, atr_len, take_profit_mult, max_hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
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
    atr = tr.rolling(atr_len, min_periods=atr_len).mean()

    hour = pd.Series(df.index.hour, index=df.index)
    dow = pd.Series(df.index.dayofweek, index=df.index)

    is_release_day = dow == RELEASE_DOW
    is_release_start = is_release_day & (hour == release_hour)

    # Cierre inmediatamente anterior a release_hour, anclado solo en la barra
    # donde arranca la ventana (causal: usa prev_close, nunca datos futuros).
    anchor_raw = prev_close.where(is_release_start)
    anchor_close = anchor_raw.ffill(limit=WINDOW_BARS_LIMIT)
    # Evita que el ancla se propague fuera del dia de release (p.ej. si el
    # ffill alcanzara el dia siguiente por huecos de datos).
    same_day_as_anchor = is_release_day | is_release_day.shift(1).fillna(False)
    anchor_close = anchor_close.where(same_day_as_anchor)

    in_window = anchor_close.notna() & atr.notna()
    drop_level = anchor_close - drop_mult * atr

    vol_max20 = (volume >= volume.rolling(20, min_periods=20).max()).astype(float)

    out = pd.DataFrame(
        {
            "atr": atr,
            "anchor_close": anchor_close,
            "drop_level": drop_level,
            "in_window": in_window.astype(float),
            "vol_max20": vol_max20,
        },
        index=df.index,
    )
    return out


def generate_signals(df, release_hour, drop_mult, atr_len, take_profit_mult, max_hold_bars):
    ind = indicators(df, release_hour, drop_mult, atr_len, take_profit_mult, max_hold_bars)

    close = df["close"]
    atr = ind["atr"]
    drop_level = ind["drop_level"]
    in_window = ind["in_window"] > 0.5
    vol_max20 = ind["vol_max20"] > 0.5

    raw_entry = in_window & vol_max20 & atr.notna() & (close < drop_level)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    close_vals = close.values
    atr_vals = atr.values
    raw_vals = raw_entry.values
    dates = df.index.date

    in_position = False
    entry_price = np.nan
    entry_atr = np.nan
    entry_day = None
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            day_changed = dates[i] != entry_day
            tp_hit = close_vals[i] >= entry_price + take_profit_mult * entry_atr
            tail_cut = close_vals[i] <= entry_price - drop_mult * entry_atr
            time_up = bars_held >= max_hold_bars

            if tp_hit or tail_cut or time_up or day_changed:
                exits[i] = True
                in_position = False
                entry_price = np.nan
                entry_atr = np.nan
                entry_day = None
                bars_held = 0
        else:
            if raw_vals[i] and not np.isnan(atr_vals[i]):
                entries[i] = True
                in_position = True
                entry_price = close_vals[i]
                entry_atr = atr_vals[i]
                entry_day = dates[i]
                bars_held = 0

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s