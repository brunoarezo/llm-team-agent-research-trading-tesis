import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (12, 22, "int"),
    "hold_bars": (2, 10, "int"),
    "atr_n": (5, 30, "int"),
    "mult_rango": (0.6, 1.6, "float"),
    "ma_n": (10, 60, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def indicators(df, hora_entrada, hold_bars, atr_n, mult_rango, ma_n):
    tr = _true_range(df)
    atr = tr.rolling(window=atr_n, min_periods=atr_n).mean()
    atr_mediana_100 = atr.rolling(window=100, min_periods=100).median()
    ma_close = df["close"].rolling(window=ma_n, min_periods=ma_n).mean()

    out = pd.DataFrame(index=df.index)
    out["true_range"] = tr
    out["atr"] = atr
    out["atr_mediana_100"] = atr_mediana_100
    out["ratio_rango"] = atr / atr_mediana_100
    out["ma_close"] = ma_close
    out["hora"] = df.index.hour
    return out


def generate_signals(df, hora_entrada, hold_bars, atr_n, mult_rango, ma_n):
    ind = indicators(df, hora_entrada, hold_bars, atr_n, mult_rango, ma_n)

    hora = df.index.hour
    close_prev = df["close"].shift(1)
    ma_prev = ind["ma_close"].shift(1)

    regimen_contenido = ind["ratio_rango"] < mult_rango
    estructura_no_bajista = close_prev > ma_prev

    entries = (
        (hora == hora_entrada)
        & regimen_contenido
        & estructura_no_bajista
        & ind["atr"].notna()
        & ind["atr_mediana_100"].notna()
        & ma_prev.notna()
    )
    entries = entries.fillna(False)

    n = len(df)
    idx_pos = np.arange(n)
    entry_positions = idx_pos[entries.to_numpy()]
    exit_flags = np.zeros(n, dtype=bool)
    exit_positions = entry_positions + hold_bars
    valid = exit_positions < n
    exit_flags[exit_positions[valid]] = True

    exits = pd.Series(exit_flags, index=df.index)

    return entries, exits