import pandas as pd
import numpy as np

# rango_n (ventana para la posición del cierre dentro del rango) se fija como
# constante interna: no es un parámetro libre porque la idea no lo sugiere
# como tal y ya usamos los 5 parámetros libres permitidos.
RANGO_N = 20

PARAM_SPACE = {
    "atr_corto": (3, 20, "int"),
    "atr_largo": (30, 120, "int"),
    "exp_min": (1.0, 2.5, "float"),
    "pos_max": (0.10, 0.50, "float"),
    "hold_max": (3, 30, "int"),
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


def indicators(df, atr_corto, atr_largo, exp_min, pos_max, hold_max):
    tr = _true_range(df)

    atr_short = tr.rolling(atr_corto, min_periods=atr_corto).mean()
    atr_long = tr.rolling(atr_largo, min_periods=atr_largo).mean()
    atr_ratio = atr_short / atr_long

    roll_min = df["low"].rolling(RANGO_N, min_periods=RANGO_N).min()
    roll_max = df["high"].rolling(RANGO_N, min_periods=RANGO_N).max()
    rng = (roll_max - roll_min).replace(0, np.nan)
    range_pos = (df["close"] - roll_min) / rng

    sma200 = df["close"].rolling(200, min_periods=200).mean()

    out = pd.DataFrame(
        {
            "atr_short": atr_short,
            "atr_long": atr_long,
            "atr_ratio": atr_ratio,
            "range_pos": range_pos,
            "sma200": sma200,
        },
        index=df.index,
    )
    return out


def generate_signals(df, atr_corto, atr_largo, exp_min, pos_max, hold_max):
    ind = indicators(df, atr_corto, atr_largo, exp_min, pos_max, hold_max)

    atr_ratio = ind["atr_ratio"]
    range_pos = ind["range_pos"]
    sma200 = ind["sma200"]
    close = df["close"]

    valid = atr_ratio.notna() & range_pos.notna() & sma200.notna()

    entries = (
        valid
        & (atr_ratio > exp_min)
        & (range_pos < pos_max)
        & (close > sma200)
    ).fillna(False)

    # Salida por reversión al centro del rango.
    exit_reversion = (range_pos > 0.5).fillna(False)

    # Salida por tiempo máximo de holding: para cada barra, cuántas barras
    # pasaron desde la última entrada observada (solo usa información pasada,
    # mediante ffill de índices ya conocidos, sin mirar al futuro).
    n = len(df)
    bar_idx = np.arange(n)
    entry_positions = np.where(entries.to_numpy(), bar_idx, np.nan)
    last_entry_idx = pd.Series(entry_positions, index=df.index).ffill()
    bars_since_entry = bar_idx - last_entry_idx.to_numpy()
    exit_hold = pd.Series(
        np.where(np.isnan(last_entry_idx.to_numpy()), False, bars_since_entry >= hold_max),
        index=df.index,
    )

    exits = (exit_reversion | exit_hold).fillna(False)

    return entries, exits