import pandas as pd
import numpy as np

PARAM_SPACE = {
    "thr_atr": (0.3, 2.5, "float"),
    "vmult": (1.0, 3.0, "float"),
    "trail_atr": (0.5, 4.0, "float"),
    "hold_max": (4, 30, "int"),
}


def _operable_frame(df):
    """Subserie de barras cuya hora de broker no es 00:00."""
    operable = df.index.hour != 0
    sub = df.loc[operable]
    return operable, sub


def _compute_base_series(sub):
    """Calcula, sobre la subserie operable, ATR(14) congelado hasta t-1,
    mediana de volumen de las 30 barras operables previas, el impulso
    close[t]-close[t-1] y la condicion de cierre fuerte dentro del rango."""
    prev_close = sub["close"].shift(1)

    tr = pd.concat(
        [
            sub["high"] - sub["low"],
            (sub["high"] - prev_close).abs(),
            (sub["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.rolling(14).mean().shift(1)
    vol_median = sub["volume"].rolling(30).median().shift(1)
    momentum = sub["close"] - prev_close
    range_pos = sub["close"] - (sub["low"] + 0.7 * (sub["high"] - sub["low"]))

    return atr, vol_median, momentum, range_pos


def indicators(df, thr_atr, vmult, trail_atr, hold_max):
    operable, sub = _operable_frame(df)
    atr, vol_median, momentum, range_pos = _compute_base_series(sub)

    out = pd.DataFrame(index=df.index)
    out["operable"] = operable
    out["atr"] = atr.reindex(df.index)
    out["vol_median"] = vol_median.reindex(df.index)
    out["momentum"] = momentum.reindex(df.index)
    out["range_pos"] = range_pos.reindex(df.index)
    out["thr_level"] = thr_atr * out["atr"]
    out["vol_level"] = vmult * out["vol_median"]
    return out


def generate_signals(df, thr_atr, vmult, trail_atr, hold_max):
    operable, sub = _operable_frame(df)
    atr, vol_median, momentum, range_pos = _compute_base_series(sub)

    range_ok = sub["close"] >= (sub["low"] + 0.7 * (sub["high"] - sub["low"]))
    cond_entry = (momentum >= thr_atr * atr) & (sub["volume"] >= vmult * vol_median) & range_ok
    cond_entry = cond_entry.fillna(False)

    closes = sub["close"]

    entries_sub = pd.Series(False, index=sub.index)
    exits_sub = pd.Series(False, index=sub.index)

    position_open = False
    atr_frozen = None
    maxc = None
    bars_held = 0

    for t in sub.index:
        c = closes.loc[t]

        if position_open:
            bars_held += 1
            if c > maxc:
                maxc = c
            exit_cond = c <= (maxc - trail_atr * atr_frozen)
            if exit_cond or bars_held >= hold_max:
                exits_sub.loc[t] = True
                position_open = False
                continue

        if not position_open and bool(cond_entry.loc[t]):
            entries_sub.loc[t] = True
            position_open = True
            atr_frozen = atr.loc[t]
            maxc = c
            bars_held = 0

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)
    entries.loc[entries_sub.index] = entries_sub
    exits.loc[exits_sub.index] = exits_sub

    return entries, exits