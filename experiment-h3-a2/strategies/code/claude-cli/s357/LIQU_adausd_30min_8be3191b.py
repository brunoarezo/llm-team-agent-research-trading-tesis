import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_len": (5, 30, "int"),
    "drop_k": (1.0, 4.0, "float"),
    "vol_frac": (0.3, 1.5, "float"),
    "stop_k": (0.5, 3.0, "float"),
    "hold_max": (3, 30, "int"),
}


def indicators(df, atr_len, drop_k, vol_frac, stop_k, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]
    volume = df["volume"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_len, min_periods=atr_len).mean()

    # retorno del cuerpo de la barra normalizado por ATR (negativo = caida vertical)
    body_ret = (close - open_) / atr

    # tics de la barra actual respecto de la barra anterior (agotamiento de flujo)
    vol_ratio = volume / volume.shift(1)

    out = pd.DataFrame(
        {
            "atr": atr,
            "body_ret": body_ret,
            "vol_ratio": vol_ratio,
        },
        index=df.index,
    )
    return out


def generate_signals(df, atr_len, drop_k, vol_frac, stop_k, hold_max):
    open_ = df["open"]
    low = df["low"]
    close = df["close"]

    ind = indicators(df, atr_len, drop_k, vol_frac, stop_k, hold_max)
    atr = ind["atr"]
    body_ret = ind["body_ret"]
    vol_ratio = ind["vol_ratio"]

    # condicion 1: la barra CERRADA anterior (t-1) fue una caida vertical
    drop_bar_prev = body_ret.shift(1) < -drop_k

    # condicion 2: el flujo de tics en la barra actual (ya cerrada en t) se agoto
    # respecto del volumen de la barra de caida (t-1)
    vol_exhausted = vol_ratio < vol_frac

    # condicion 3: no hay continuacion de la cascada: el close de t recupera
    # el low de la barra de caida (t-1)
    no_continuation = close >= low.shift(1)

    entries = (drop_bar_prev & vol_exhausted & no_continuation).fillna(False)

    # anclas de la barra de caida (open y low de t-1), propagadas hacia
    # adelante solo desde la ultima entrada, para evaluar las salidas sin
    # usar informacion futura
    anchor_open_raw = open_.shift(1).where(entries)
    anchor_low_raw = low.shift(1).where(entries)
    anchor_atr_raw = atr.where(entries)

    anchor_open = anchor_open_raw.ffill()
    anchor_low = anchor_low_raw.ffill()
    anchor_atr = anchor_atr_raw.ffill()

    entry_id = entries.cumsum()
    bars_since_entry = pd.Series(
        np.arange(len(df)), index=df.index
    ).groupby(entry_id).cumcount()

    has_anchor = entry_id > 0

    recovered = close > anchor_open
    cascade_continued = close < (anchor_low - stop_k * anchor_atr)
    held_too_long = bars_since_entry >= hold_max

    exits = (has_anchor & (recovered | cascade_continued | held_too_long)).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits