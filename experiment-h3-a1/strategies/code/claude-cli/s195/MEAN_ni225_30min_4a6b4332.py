import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "vol_n": (5, 30, "int"),
    "k_rango": (1.0, 3.0, "float"),
    "k_tics": (1.0, 3.0, "float"),
    "hold_bars": (1, 10, "int"),
}


def indicators(df, atr_n, vol_n, k_rango, k_tics, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]
    prev_close = close.shift(1)

    # True Range y ATR calculados SOLO con barras previas (shift(1)) para no
    # dejar que el propio rango extremo de la barra de señal infle su umbral.
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean().shift(1)

    rango = high - low
    range_ratio = rango / atr

    # Media de volumen previa (shift(1)) por la misma razón: el tic-spike de
    # la barra de señal no debe formar parte de su propia línea base.
    vol_avg = volume.rolling(vol_n, min_periods=vol_n).mean().shift(1)
    vol_ratio = volume / vol_avg

    close_pos = (close - low) / rango.replace(0, np.nan)
    bearish = (close < prev_close).astype(float)

    out = pd.DataFrame(
        {
            "range": rango,
            "atr": atr,
            "range_ratio": range_ratio,
            "volume": volume,
            "vol_avg": vol_avg,
            "vol_ratio": vol_ratio,
            "close_pos": close_pos,
            "bearish": bearish,
            "signal_high": high,
        },
        index=df.index,
    )
    return out


def generate_signals(df, atr_n, vol_n, k_rango, k_tics, hold_bars):
    ind = indicators(df, atr_n, vol_n, k_rango, k_tics, hold_bars)

    close = df["close"]
    low = df["low"]
    prev_close = close.shift(1)

    raw_entry = (
        (ind["range"] > k_rango * ind["atr"])
        & (ind["volume"] > k_tics * ind["vol_avg"])
        & (close > low + 0.66 * ind["range"])
        & (close < prev_close)
    ).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    raw_entry_vals = raw_entry.to_numpy()
    signal_high_vals = ind["signal_high"].to_numpy()
    close_vals = close.to_numpy()

    in_position = False
    entry_bar = -1
    signal_high = np.nan

    for i in range(n):
        if in_position:
            bars_held = i - entry_bar
            if close_vals[i] > signal_high or bars_held >= hold_bars:
                exits.iloc[i] = True
                in_position = False

        # Nueva señal solo si estamos planos y existe barra siguiente donde
        # ejecutar la entrada en apertura (nunca se usa información futura:
        # la condición se evalúa con la barra i ya cerrada).
        if (not in_position) and raw_entry_vals[i] and (i + 1 < n):
            entries.iloc[i] = True
            in_position = True
            entry_bar = i + 1
            signal_high = signal_high_vals[i]

    return entries, exits