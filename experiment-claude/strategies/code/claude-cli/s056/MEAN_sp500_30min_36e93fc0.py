import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (10, 60, "int"),        # barras usadas para percentil de retornos, volumen medio, SMA y ATR
    "percentil": (1.0, 20.0, "float"),  # percentil bajo de retornos que define caida anomala
    "vol_mult": (1.1, 4.0, "float"),    # multiplo del volumen medio que define pico climatico
    "max_barras": (3, 40, "int"),       # barras maximas en posicion antes de salir por tiempo
    "atr_mult": (0.5, 4.0, "float"),    # multiplo del ATR bajo el minimo de entrada para el stop
}


def indicators(df, ventana, percentil, vol_mult, max_barras, atr_mult):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    ret = close.pct_change()
    q = percentil / 100.0
    roll_pct = ret.rolling(window=ventana, min_periods=ventana).quantile(q)

    volume_ma = volume.rolling(window=ventana, min_periods=ventana).mean()
    volume_ratio = volume / volume_ma

    bar_range = (high - low).replace(0, np.nan)
    close_pos = (close - low) / bar_range

    sma = close.rolling(window=ventana, min_periods=ventana).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=ventana, min_periods=ventana).mean()

    out = pd.DataFrame(index=df.index)
    out["ret"] = ret
    out["roll_pct"] = roll_pct
    out["volume_ratio"] = volume_ratio
    out["close_pos"] = close_pos
    out["sma"] = sma
    out["atr"] = atr
    return out


def generate_signals(df, ventana, percentil, vol_mult, max_barras, atr_mult):
    ind = indicators(df, ventana, percentil, vol_mult, max_barras, atr_mult)

    ret = ind["ret"]
    roll_pct = ind["roll_pct"]
    volume_ratio = ind["volume_ratio"]
    close_pos = ind["close_pos"]
    sma = ind["sma"]
    atr = ind["atr"]

    raw_entry = (ret <= roll_pct) & (volume_ratio >= vol_mult) & (close_pos <= (1.0 / 3.0))

    close = df["close"]
    low = df["low"]

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_position = 0
    entry_low = np.nan
    entry_atr = np.nan

    n_rows = len(df)
    for i in range(n_rows):
        if not in_position:
            if (
                bool(raw_entry.iloc[i])
                and not np.isnan(sma.iloc[i])
                and not np.isnan(atr.iloc[i])
            ):
                entries.iloc[i] = True
                in_position = True
                bars_in_position = 0
                entry_low = low.iloc[i]
                entry_atr = atr.iloc[i]
        else:
            bars_in_position += 1
            stop_level = entry_low - atr_mult * entry_atr
            cond_recovery = close.iloc[i] > sma.iloc[i]
            cond_time = bars_in_position >= max_barras
            cond_stop = close.iloc[i] < stop_level
            if cond_recovery or cond_time or cond_stop:
                exits.iloc[i] = True
                in_position = False

    return entries, exits