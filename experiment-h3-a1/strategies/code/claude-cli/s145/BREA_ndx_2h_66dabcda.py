import pandas as pd
import numpy as np

PARAM_SPACE = {
    "donchian_n": (10, 60, "int"),
    "vol_mult": (1.0, 3.0, "float"),
    "tp_atr": (1.0, 5.0, "float"),
    "hold_max": (5, 40, "int"),
}


def indicators(df, donchian_n, vol_mult, tp_atr, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    # Máximo de las 'donchian_n' barras ANTERIORES (excluye la barra actual)
    donchian_high = high.shift(1).rolling(donchian_n).max()

    # Actividad (volumen/tics) respecto a la media de las últimas 50 barras
    vol_ma50 = volume.rolling(50).mean()
    volume_ratio = volume / vol_ma50

    # ATR(14) clásico, usa solo datos hasta la barra actual
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr14 = tr.rolling(14).mean()

    out = pd.DataFrame(
        {
            "donchian_high": donchian_high,
            "vol_ma50": vol_ma50,
            "volume_ratio": volume_ratio,
            "atr14": atr14,
        },
        index=df.index,
    )
    return out


def generate_signals(df, donchian_n, vol_mult, tp_atr, hold_max):
    ind = indicators(df, donchian_n, vol_mult, tp_atr, hold_max)

    close_vals = df["close"].values
    donchian_high_vals = ind["donchian_high"].values
    volume_ratio_vals = ind["volume_ratio"].values
    atr_vals = ind["atr14"].values

    n = len(df)
    raw_entry = (close_vals > donchian_high_vals) & (volume_ratio_vals > vol_mult)

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    entry_price = 0.0
    entry_atr = 0.0
    bars_held = 0

    for i in range(n):
        if not in_position:
            if raw_entry[i] and not np.isnan(donchian_high_vals[i]) and not np.isnan(atr_vals[i]):
                in_position = True
                entry_price = close_vals[i]
                entry_atr = atr_vals[i]
                bars_held = 0
                entries_arr[i] = True
        else:
            bars_held += 1
            target = entry_price + tp_atr * entry_atr
            if close_vals[i] >= target or bars_held >= hold_max:
                exits_arr[i] = True
                in_position = False

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)
    return entries, exits