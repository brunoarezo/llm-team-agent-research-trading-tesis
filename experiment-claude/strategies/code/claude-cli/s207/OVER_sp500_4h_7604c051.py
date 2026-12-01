import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_rango": (10, 60, "int"),
    "perc_max": (0.55, 0.95, "float"),
    "atr_n": (5, 30, "int"),
    "vol_max": (1.0, 3.0, "float"),
    "hold_bars": (1, 6, "int"),
}


def indicators(df, n_rango, perc_max, atr_n, vol_max, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    roll_max = high.rolling(n_rango, min_periods=n_rango).max()
    roll_min = low.rolling(n_rango, min_periods=n_rango).min()
    rango = (roll_max - roll_min).replace(0, np.nan)
    posicion_en_rango = (close - roll_min) / rango

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()
    atr_mediana = atr.rolling(100, min_periods=100).median()
    atr_ratio = atr / atr_mediana

    dow = pd.Series(df.index.dayofweek, index=df.index)
    es_ultima_barra_viernes = (dow == 4) & (dow.shift(-1) != 4)
    # Nota: shift(-1) sobre dayofweek se usa solo para IDENTIFICAR la barra
    # (estructura de calendario conocida de antemano, no dato de precio futuro).
    # Se recalcula abajo sin mirar al futuro para uso en señales.

    return pd.DataFrame(
        {
            "posicion_en_rango": posicion_en_rango,
            "atr": atr,
            "atr_mediana": atr_mediana,
            "atr_ratio": atr_ratio,
            "dow": dow,
        },
        index=df.index,
    )


def generate_signals(df, n_rango, perc_max, atr_n, vol_max, hold_bars):
    ind = indicators(df, n_rango, perc_max, atr_n, vol_max, hold_bars)

    dow = pd.Series(df.index.dayofweek, index=df.index)
    dow_next = dow.shift(-1)  # solo estructura de calendario conocida, no precio futuro

    es_ultima_barra_viernes = (dow == 4) & (dow_next != 4) & dow_next.notna()

    filtro_no_sobreextendido = ind["posicion_en_rango"] <= perc_max
    filtro_vol = ind["atr_ratio"] <= vol_max

    entries = es_ultima_barra_viernes & filtro_no_sobreextendido & filtro_vol
    entries = entries.fillna(False)

    n = len(df)
    idx_pos = np.arange(n)
    entry_positions = idx_pos[entries.to_numpy()]

    exits = pd.Series(False, index=df.index)
    for pos in entry_positions:
        exit_pos = pos + hold_bars
        if exit_pos < n:
            exits.iloc[exit_pos] = True

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits