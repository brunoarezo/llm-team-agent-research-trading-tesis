import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_range": (5, 30, "int"),         # ventana para el rango de compresión y el máximo de ruptura
    "comp_pct": (0.05, 0.40, "float"), # percentil de compresión (bajo => rango muy comprimido)
    "pct_window": (50, 300, "int"),    # ventana histórica sobre la que se mide el percentil de ancho
    "vol_mult": (1.0, 3.0, "float"),   # múltiplo de volumen medio exigido en la ruptura
    "exit_ma": (5, 50, "int"),         # media móvil de salida por pérdida de momentum
}

# Múltiplo fijo (no libre) del ancho de compresión usado para el trailing stop,
# tal como especifica la idea ("1.5 veces el ancho del rango de compresión").
_TRAIL_MULT = 1.5


def indicators(df, n_range, comp_pct, pct_window, vol_mult, exit_ma):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    n_range = int(n_range)
    pct_window = int(pct_window)
    exit_ma = int(exit_ma)

    # Ancho del rango reciente (incluye la barra actual, ya cerrada).
    range_high = high.rolling(n_range, min_periods=n_range).max()
    range_low = low.rolling(n_range, min_periods=n_range).min()
    range_width = (range_high - range_low) / close

    # Umbral de compresión: percentil comp_pct del ancho sobre las últimas
    # pct_window barras, usando solo información hasta la barra actual.
    comp_threshold = range_width.rolling(pct_window, min_periods=pct_window).quantile(comp_pct)

    # Máximo de las n_range barras ANTERIORES a la actual (excluye la barra t).
    breakout_high = high.rolling(n_range, min_periods=n_range).max().shift(1)

    # Volumen medio de las 50 barras previas (excluye la barra actual).
    volume_ma50 = volume.rolling(50, min_periods=50).mean().shift(1)

    # Media móvil de salida.
    exit_ma_line = close.rolling(exit_ma, min_periods=exit_ma).mean()

    out = pd.DataFrame(index=df.index)
    out["range_width"] = range_width
    out["comp_threshold"] = comp_threshold
    out["breakout_high"] = breakout_high
    out["volume_ma50"] = volume_ma50
    out["exit_ma_line"] = exit_ma_line
    out["is_compressed"] = (range_width < comp_threshold).astype(float)
    return out


def generate_signals(df, n_range, comp_pct, pct_window, vol_mult, exit_ma):
    ind = indicators(df, n_range, comp_pct, pct_window, vol_mult, exit_ma)

    close = df["close"]
    volume = df["volume"]

    range_width = ind["range_width"]
    comp_threshold = ind["comp_threshold"]
    breakout_high = ind["breakout_high"]
    volume_ma50 = ind["volume_ma50"]
    exit_ma_line = ind["exit_ma_line"]

    # Compresión confirmada en t-1 (barra cerrada previa a la ruptura).
    is_compressed_prev = (range_width < comp_threshold).shift(1).fillna(False)

    vol_ok = volume > (vol_mult * volume_ma50)

    raw_entry = (
        is_compressed_prev
        & (close > breakout_high)
        & vol_ok
        & breakout_high.notna()
        & volume_ma50.notna()
        & comp_threshold.notna()
    )

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close_v = close.to_numpy()
    raw_entry_v = raw_entry.to_numpy()
    exit_ma_v = exit_ma_line.to_numpy()
    range_width_v = range_width.to_numpy()

    in_position = False
    running_max = np.nan
    comp_width_at_entry = np.nan

    for i in range(n):
        c = close_v[i]

        if in_position:
            if c > running_max:
                running_max = c

            trail_level = running_max * (1.0 - _TRAIL_MULT * comp_width_at_entry)
            trail_exit = (not np.isnan(comp_width_at_entry)) and (c < trail_level)

            ma_val = exit_ma_v[i]
            ma_exit = (not np.isnan(ma_val)) and (c < ma_val)

            if trail_exit or ma_exit:
                exits.iloc[i] = True
                in_position = False
                running_max = np.nan
                comp_width_at_entry = np.nan
        else:
            if raw_entry_v[i]:
                entries.iloc[i] = True
                in_position = True
                running_max = c
                # Ancho de compresión de referencia: el de la barra previa a la ruptura.
                comp_width_at_entry = range_width_v[i - 1] if i > 0 else range_width_v[i]
                if np.isnan(comp_width_at_entry):
                    comp_width_at_entry = 0.0

    return entries, exits