import pandas as pd
import numpy as np

PARAM_SPACE = {
    "trend_n": (50, 300, "int"),
    "drop_atr": (0.5, 3.0, "float"),
    "vol_mult": (1.2, 4.0, "float"),
    "stop_atr": (0.5, 3.0, "float"),
    "max_hold": (3, 30, "int"),
}

# Constantes internas fijas (no son parámetros libres): ventana de ATR,
# ventana de la media móvil de volumen de tics, y umbral de cierre bajo
# en el rango de la barra.
_ATR_N = 14
_VOL_N = 20
_CLOSE_LOW_PCT = 0.30


def indicators(df, trend_n, drop_atr, vol_mult, stop_atr, max_hold):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    prev_close = close.shift(1)

    # Régimen: media móvil de cierre para definir tendencia alcista.
    sma_trend = close.rolling(trend_n, min_periods=trend_n).mean()

    # ATR (rango verdadero medio, ventana fija) para medir la magnitud
    # de la barra en unidades comparables.
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(_ATR_N, min_periods=_ATR_N).mean()

    # Retorno de la barra actual (cierre vs cierre previo) normalizado
    # por el ATR: magnitud de la caída en unidades de volatilidad.
    bar_return_atr = (close - prev_close) / atr.replace(0, np.nan)

    # Actividad de bróker (tics) relativa a su propia media reciente.
    vol_ma = volume.rolling(_VOL_N, min_periods=_VOL_N).mean()
    vol_ratio = volume / vol_ma.replace(0, np.nan)

    # Ubicación del cierre dentro del rango high-low de su propia barra.
    bar_range = (high - low).replace(0, np.nan)
    close_loc = (close - low) / bar_range

    out = pd.DataFrame(
        {
            "sma_trend": sma_trend,
            "atr": atr,
            "bar_return_atr": bar_return_atr,
            "vol_ratio": vol_ratio,
            "close_loc": close_loc,
        },
        index=df.index,
    )
    return out


def generate_signals(df, trend_n, drop_atr, vol_mult, stop_atr, max_hold):
    ind = indicators(df, trend_n, drop_atr, vol_mult, stop_atr, max_hold)

    close = df["close"]
    high = df["high"]
    low = df["low"]

    regime_bull = close > ind["sma_trend"]
    capitulation = ind["bar_return_atr"] < -drop_atr
    vol_spike = ind["vol_ratio"] > vol_mult
    close_near_low = ind["close_loc"] < _CLOSE_LOW_PCT

    entries = (regime_bull & capitulation & vol_spike & close_near_low).fillna(False)

    n = len(df)
    close_vals = close.to_numpy()
    high_vals = high.to_numpy()
    low_vals = low.to_numpy()
    atr_vals = ind["atr"].to_numpy()
    entries_vals = entries.to_numpy()

    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1
    entry_high = np.nan
    entry_low = np.nan
    entry_atr = np.nan

    for i in range(n):
        if not in_position:
            if entries_vals[i]:
                in_position = True
                entry_idx = i
                entry_high = high_vals[i]
                entry_low = low_vals[i]
                entry_atr = atr_vals[i]
        else:
            bars_held = i - entry_idx
            stop_level = entry_low - stop_atr * entry_atr

            hit_target = close_vals[i] > entry_high
            hit_stop = close_vals[i] < stop_level
            hit_time = bars_held >= max_hold

            if hit_target or hit_stop or hit_time:
                exits_arr[i] = True
                in_position = False
                entry_idx = -1
                entry_high = np.nan
                entry_low = np.nan
                entry_atr = np.nan

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits