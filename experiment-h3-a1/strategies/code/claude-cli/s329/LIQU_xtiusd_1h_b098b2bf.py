import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_len": (7, 28, "int"),
    "drop_bars": (2, 10, "int"),
    "atr_mult": (0.8, 3.0, "float"),
    "sl_atr_mult": (0.2, 1.2, "float"),
    "hold_max": (5, 40, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr


def indicators(df, atr_len, drop_bars, atr_mult, sl_atr_mult, hold_max):
    tr = _true_range(df)
    atr = tr.rolling(atr_len, min_periods=atr_len).mean()

    close_change = df["close"] - df["close"].shift(drop_bars)
    drop_threshold = -atr_mult * atr

    # Barra A: pánico (caída desproporcionada respecto a su propia volatilidad)
    panic_bar = close_change < drop_threshold

    # Rango verdadero de la barra actual (para comparar B contra A)
    true_range = tr

    # Barra B: agotamiento de flujo -> rango contraído respecto a la barra A previa,
    # y cierre por encima del mínimo de la barra A previa
    prev_panic = panic_bar.shift(1)
    prev_true_range = true_range.shift(1)
    prev_low = df["low"].shift(1)
    prev_high = df["high"].shift(1)

    exhaustion_bar = prev_panic & (true_range < prev_true_range) & (df["close"] > prev_low)

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["close_change"] = close_change
    out["drop_threshold"] = drop_threshold
    out["panic_bar"] = panic_bar.astype(float)
    out["true_range"] = true_range
    out["exhaustion_bar"] = exhaustion_bar.astype(float)
    out["panic_bar_low"] = prev_low
    out["panic_bar_high"] = prev_high
    return out


def generate_signals(df, atr_len, drop_bars, atr_mult, sl_atr_mult, hold_max):
    ind = indicators(df, atr_len, drop_bars, atr_mult, sl_atr_mult, hold_max)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    exhaustion_bar = ind["exhaustion_bar"].fillna(0).astype(bool).to_numpy()
    atr = ind["atr"].to_numpy()

    close = df["close"].to_numpy()
    high = df["high"].to_numpy()
    low = df["low"].to_numpy()

    # Nivel de referencia de la barra A: máximo/mínimo de la barra de pánico,
    # que en el índice de la barra de confirmación B es panic_bar_high/low (barra A = i-1 respecto a B)
    panic_high = ind["panic_bar_high"].to_numpy()
    panic_low = ind["panic_bar_low"].to_numpy()

    in_position = False
    entry_idx = -1
    target_level = np.nan
    stop_level = np.nan

    for i in range(n):
        if not in_position:
            # Entrada en la apertura de la barra siguiente a B => B es la barra i-1
            if i >= 1 and exhaustion_bar[i - 1]:
                a_high = panic_high[i - 1]
                a_low = panic_low[i - 1]
                a_atr = atr[i - 1]
                if not (np.isnan(a_high) or np.isnan(a_low) or np.isnan(a_atr)):
                    entries.iloc[i] = True
                    in_position = True
                    entry_idx = i
                    target_level = a_high
                    stop_level = a_low - sl_atr_mult * a_atr
        else:
            bars_held = i - entry_idx
            exit_now = False

            if close[i] > target_level:
                exit_now = True
            elif close[i] < stop_level:
                exit_now = True
            elif bars_held >= hold_max:
                exit_now = True

            if exit_now:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                target_level = np.nan
                stop_level = np.nan

    return entries, exits