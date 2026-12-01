import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "k_exp": (1.1, 2.5, "float"),
    "pos_min": (0.5, 0.9, "float"),
    "hold_bars": (2, 20, "int"),
}


def indicators(df, atr_n, k_exp, pos_min, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    # ATR calculado con barras cerradas hasta la anterior (excluye la barra actual)
    atr = tr.shift(1).rolling(window=atr_n, min_periods=atr_n).mean()

    bar_range = (high - low)
    close_pos = (close - low) / bar_range.replace(0, np.nan)

    is_bearish_bar = (close < open_).astype(float)
    range_expansion = tr / atr

    out = pd.DataFrame(index=df.index)
    out["tr"] = tr
    out["atr"] = atr
    out["range_expansion"] = range_expansion
    out["close_pos"] = close_pos
    out["is_bearish_bar"] = is_bearish_bar
    return out


def generate_signals(df, atr_n, k_exp, pos_min, hold_bars):
    ind = indicators(df, atr_n, k_exp, pos_min, hold_bars)

    high = df["high"]
    close = df["close"]

    bearish = df["close"] < df["open"]
    expansion = ind["tr"] > (k_exp * ind["atr"])
    upper_half_close = ind["close_pos"] > pos_min

    signal_bar = bearish & expansion & upper_half_close & ind["atr"].notna()

    # La entrada se ejecuta en la apertura de la barra siguiente:
    # desplazamos la señal una barra hacia adelante (uso de información pasada, no futura).
    entries = signal_bar.shift(1).fillna(False).astype(bool)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    signal_high = high.where(signal_bar)
    entry_idx = np.flatnonzero(entries.to_numpy())

    for i in entry_idx:
        # la barra de señal es la anterior a la entrada (i-1)
        sig_idx = i - 1
        if sig_idx < 0:
            continue
        target_high = high.iloc[sig_idx]

        max_exit = min(i + hold_bars, n - 1)
        exit_pos = max_exit  # por defecto, salida por tiempo

        for j in range(i, max_exit + 1):
            if close.iloc[j] > target_high:
                exit_pos = j
                break

        exits.iloc[exit_pos] = True

    return entries, exits