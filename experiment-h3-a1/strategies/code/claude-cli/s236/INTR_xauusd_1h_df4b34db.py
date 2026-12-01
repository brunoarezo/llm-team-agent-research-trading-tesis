import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (17, 23, "int"),
    "lookback_caida": (1, 8, "int"),
    "ma_larga": (50, 250, "int"),
    "hold_bars": (4, 20, "int"),
    "atr_mult": (0.5, 4.0, "float"),
}


def indicators(df, hora_entrada, lookback_caida, ma_larga, hold_bars, atr_mult):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_larga = close.rolling(ma_larga, min_periods=ma_larga).mean()
    close_lookback = close.shift(lookback_caida)

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr14 = tr.rolling(14, min_periods=14).mean()

    hour = pd.Series(df.index.hour, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["close"] = close
    out["sma_larga"] = sma_larga
    out["close_lookback"] = close_lookback
    out["atr14"] = atr14
    out["hour"] = hour
    out["stop_level"] = low - atr_mult * atr14
    return out


def generate_signals(df, hora_entrada, lookback_caida, ma_larga, hold_bars, atr_mult):
    ind = indicators(df, hora_entrada, lookback_caida, ma_larga, hold_bars, atr_mult)

    close = df["close"]
    n = len(df)

    valid_entry = (
        (ind["hour"] == hora_entrada)
        & ind["close_lookback"].notna()
        & ind["sma_larga"].notna()
        & ind["atr14"].notna()
        & (close < ind["close_lookback"])
        & (close > ind["sma_larga"])
    )

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close_vals = close.values
    stop_vals = ind["stop_level"].values
    entry_idx = np.where(valid_entry.values)[0]

    last_exit_pos = -1
    for i in entry_idx:
        # una sola entrada activa a la vez (el filtro de una entrada por día
        # natural ya lo garantiza el propio disparador horario, esto es
        # solo una salvaguarda ante hold_bars largos)
        if i <= last_exit_pos:
            continue

        stop_level = stop_vals[i]
        hold_exit_pos = min(i + hold_bars, n - 1)
        exit_pos = hold_exit_pos

        for j in range(i + 1, hold_exit_pos + 1):
            if close_vals[j] < stop_level:
                exit_pos = j
                break

        entries.iloc[i] = True
        exits.iloc[exit_pos] = True
        last_exit_pos = exit_pos

    return entries, exits