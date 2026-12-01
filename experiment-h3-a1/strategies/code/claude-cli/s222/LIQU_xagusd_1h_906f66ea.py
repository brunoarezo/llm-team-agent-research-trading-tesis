import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "drop_mult": (0.5, 3.0, "float"),
    "vol_mult": (1.0, 4.0, "float"),
    "hold_bars": (2, 20, "int"),
}


def indicators(df, atr_n, drop_mult, vol_mult, hold_bars):
    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    prev_close = close.shift(1)

    # True range y ATR clasico, usando solo datos hasta la barra actual.
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()
    # Se usa el ATR "previo" (excluye la barra en curso) como medida de
    # volatilidad normal, no contaminada por el propio desplazamiento que
    # se esta evaluando.
    atr_prev = atr.shift(1)

    # Mediana de volumen de las barras anteriores (excluye la barra actual)
    # como linea base de actividad "normal".
    volume_median_prev = volume.rolling(atr_n, min_periods=atr_n).median().shift(1)

    adverse_drop = open_ - low          # desplazamiento adverso intrabarra
    full_recovery = close - open_       # recuperacion (positiva si cierra por encima de la apertura)
    drop_threshold = drop_mult * atr_prev
    volume_ratio = volume / volume_median_prev

    out = pd.DataFrame(
        {
            "true_range": tr,
            "atr": atr,
            "atr_prev": atr_prev,
            "adverse_drop": adverse_drop,
            "full_recovery": full_recovery,
            "drop_threshold": drop_threshold,
            "volume_median_prev": volume_median_prev,
            "volume_ratio": volume_ratio,
        },
        index=df.index,
    )
    return out


def generate_signals(df, atr_n, drop_mult, vol_mult, hold_bars):
    ind = indicators(df, atr_n, drop_mult, vol_mult, hold_bars)

    open_ = df["open"]
    close = df["close"]
    high = df["high"]
    volume = df["volume"]

    cond_drop = ind["adverse_drop"] >= ind["drop_threshold"]
    cond_recovery = close > open_
    cond_volume = volume > (vol_mult * ind["volume_median_prev"])
    valid = ind["atr_prev"].notna() & ind["volume_median_prev"].notna()

    raw_entries = (cond_drop & cond_recovery & cond_volume & valid).fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    raw_entries_arr = raw_entries.to_numpy()
    high_arr = high.to_numpy()
    n = len(df)

    in_position = False
    bars_in_trade = 0
    target_price = np.nan

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            if high_arr[i] >= target_price or bars_in_trade >= hold_bars:
                exits.iloc[i] = True
                in_position = False
                bars_in_trade = 0
                target_price = np.nan
            continue

        if raw_entries_arr[i]:
            entries.iloc[i] = True
            in_position = True
            bars_in_trade = 0
            target_price = high_arr[i]

    return entries, exits