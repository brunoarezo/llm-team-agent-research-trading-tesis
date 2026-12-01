import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "vent_tics": (15, 100, "int"),
    "percentil_tics": (5, 35, "float"),
    "umbral_atr": (0.3, 1.2, "float"),
    "hold_bars": (1, 10, "int"),
}


def indicators(df, vent_tics, percentil_tics, umbral_atr, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    # media movil del cierre sobre vent_tics barras (solo pasado)
    ma = close.rolling(window=vent_tics, min_periods=vent_tics).mean()

    # ATR (True Range) sobre vent_tics barras
    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(window=vent_tics, min_periods=vent_tics).mean()

    # percentil rodante del volumen de tics (volume) usando solo barras pasadas (incluye la actual)
    def _pct_rank_last(x):
        if len(x) < 2:
            return np.nan
        last = x[-1]
        return (x < last).sum() / (len(x) - 1) * 100.0

    vol_pct_rank = volume.rolling(window=vent_tics, min_periods=vent_tics).apply(
        _pct_rank_last, raw=True
    )

    # distancia del cierre por debajo de la media en unidades de ATR
    dist_atr = (close - ma) / atr.replace(0, np.nan)

    out = pd.DataFrame(
        {
            "ma": ma,
            "atr": atr,
            "vol_pct_rank": vol_pct_rank,
            "dist_atr": dist_atr,
        },
        index=df.index,
    )
    return out


def generate_signals(df, vent_tics, percentil_tics, umbral_atr, hold_bars):
    close = df["close"]
    ind = indicators(df, vent_tics, percentil_tics, umbral_atr, hold_bars)

    ma = ind["ma"]
    vol_pct_rank = ind["vol_pct_rank"]
    dist_atr = ind["dist_atr"]

    is_friday = df.index.to_series(index=df.index).dt.dayofweek == 4

    valid = ma.notna() & vol_pct_rank.notna() & dist_atr.notna()

    # condicion en la barra cerrada: tics muy bajos y cierre por debajo de la media en >= umbral_atr * ATR
    condicion = (
        is_friday
        & valid
        & (vol_pct_rank < percentil_tics)
        & (dist_atr < -umbral_atr)
    )

    # entrada en la apertura de la barra siguiente -> señal desplazada una barra hacia adelante
    entries = condicion.shift(1, fill_value=False)
    entries = entries.fillna(False).astype(bool)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    entry_price = np.nan
    stop_level = np.nan

    close_vals = close.values
    ma_vals = ma.values
    atr_vals = ind["atr"].values
    entries_vals = entries.values

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            recovered_ma = (
                not np.isnan(ma_vals[i]) and close_vals[i] >= ma_vals[i]
            )
            timed_out = bars_held >= hold_bars
            stopped_out = (
                not np.isnan(stop_level) and close_vals[i] < stop_level
            )

            if recovered_ma or timed_out or stopped_out:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                entry_price = np.nan
                stop_level = np.nan
                # no se puede entrar y salir en la misma barra
                continue

        if (not in_position) and entries_vals[i]:
            in_position = True
            entry_idx = i
            entry_price = close_vals[i]
            atr_at_entry = atr_vals[i - 1] if i > 0 else atr_vals[i]
            if np.isnan(atr_at_entry):
                atr_at_entry = atr_vals[i]
            stop_level = entry_price - 2.0 * umbral_atr * atr_at_entry

    entries = entries & (~exits)

    return entries, exits