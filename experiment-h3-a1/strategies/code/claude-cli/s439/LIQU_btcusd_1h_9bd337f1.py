import pandas as pd
import numpy as np

PARAM_SPACE = {
    "drop_bars": (2, 8, "int"),
    "drop_atr": (1.5, 5.0, "float"),
    "vol_ratio": (1.2, 5.0, "float"),
    "recover_frac": (0.2, 0.8, "float"),
    "hold_bars": (4, 48, "int"),
}


def indicators(df, drop_bars, drop_atr, vol_ratio, recover_frac, hold_bars):
    eps = 1e-12
    close = df["close"]
    high = df["high"]
    low = df["low"]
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
    atr24 = tr.rolling(24, min_periods=24).mean()

    r = close / close.shift(drop_bars) - 1
    atr_frac = atr24 / close
    caida_norm = -r / (atr_frac + eps)

    vol_ma72 = volume.rolling(72, min_periods=72).mean()
    act = volume / (vol_ma72 + eps)

    rango = high - low
    pos_cierre = (close - low) / (rango + eps)

    out = pd.DataFrame(index=df.index)
    out["r"] = r
    out["atr24"] = atr24
    out["caida_norm"] = caida_norm
    out["act"] = act
    out["pos_cierre"] = pos_cierre
    return out


def generate_signals(df, drop_bars, drop_atr, vol_ratio, recover_frac, hold_bars):
    ind = indicators(df, drop_bars, drop_atr, vol_ratio, recover_frac, hold_bars)

    caida_norm = ind["caida_norm"]
    act = ind["act"]
    pos_cierre = ind["pos_cierre"]
    r = ind["r"]

    cond_entry_raw = (
        (caida_norm >= drop_atr)
        & (act >= vol_ratio)
        & (pos_cierre <= 0.34)
    ).fillna(False)

    n = len(df)
    close = df["close"].values
    cond_arr = cond_entry_raw.values
    caida_en_entrada_arr = (-r).values  # tramo caído (fracción positiva)

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_price = 0.0
    entry_bar = -1
    caida_en_entrada = 0.0

    for i in range(n):
        if not in_position:
            if cond_arr[i] and not np.isnan(caida_en_entrada_arr[i]):
                entries[i] = True
                in_position = True
                entry_price = close[i]
                entry_bar = i
                caida_en_entrada = caida_en_entrada_arr[i]
        else:
            target = entry_price * (1 + recover_frac * caida_en_entrada)
            bars_held = i - entry_bar
            if close[i] >= target or bars_held >= hold_bars:
                exits[i] = True
                in_position = False

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits