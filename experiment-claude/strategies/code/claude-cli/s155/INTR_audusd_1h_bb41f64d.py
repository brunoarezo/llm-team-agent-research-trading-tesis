import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_n": (20, 120, "int"),
    "pct_vol": (5.0, 30.0, "float"),
    "hold_bars": (2, 12, "int"),
    "stop_atr": (0.5, 3.0, "float"),
}


def indicators(df, vol_n, pct_vol, hold_bars, stop_atr):
    close = df["close"]
    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    # Percentil del volumen de tics sobre las últimas vol_n barras CERRADAS
    # (excluye la barra actual desplazando la ventana un paso hacia atrás)
    vol_rank_pct = (
        volume.shift(1)
        .rolling(vol_n, min_periods=vol_n)
        .rank(pct=True)
    )
    # Posición de la barra actual dentro de su propia ventana histórica:
    # comparamos el volumen actual con la distribución de los vol_n anteriores
    vol_percentile_rank = volume.rolling(vol_n + 1, min_periods=vol_n + 1).apply(
        lambda x: (x[:-1] < x[-1]).mean() * 100.0, raw=True
    )

    bar_range = (high - low).replace(0, np.nan)
    close_position_in_range = (close - low) / bar_range

    bearish_bar = (close < open_).astype(float)
    lower_third = (close_position_in_range <= (1.0 / 3.0)).astype(float)

    # ATR de 14 barras (Wilder simplificado con media móvil simple sobre TR)
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr14 = tr.rolling(14, min_periods=14).mean()

    exhaustion_condition = (
        (vol_percentile_rank <= pct_vol)
        & (bearish_bar == 1.0)
        & (lower_third == 1.0)
    ).astype(float)

    out = pd.DataFrame(index=df.index)
    out["vol_percentile_rank"] = vol_percentile_rank
    out["close_position_in_range"] = close_position_in_range
    out["bearish_bar"] = bearish_bar
    out["atr14"] = atr14
    out["exhaustion_condition"] = exhaustion_condition
    out["entry_bar_high"] = high  # referencia para la salida por normalización
    out["hold_bars_param"] = float(hold_bars)
    out["stop_atr_param"] = float(stop_atr)
    return out


def generate_signals(df, vol_n, pct_vol, hold_bars, stop_atr):
    ind = indicators(df, vol_n, pct_vol, hold_bars, stop_atr)

    entries = ind["exhaustion_condition"] == 1.0
    entries = entries.fillna(False)

    n = len(df)
    high = df["high"].to_numpy()
    close = df["close"].to_numpy()
    atr = ind["atr14"].to_numpy()
    entries_arr = entries.to_numpy()

    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1
    entry_price = np.nan
    entry_bar_high = np.nan
    stop_price = np.nan
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1

            # Stop: precio (close) cae stop_atr * ATR por debajo del precio de entrada
            hit_stop = (not np.isnan(stop_price)) and (close[i] < stop_price)
            # Objetivo de normalización: precio supera el máximo de la barra de entrada
            hit_target = (not np.isnan(entry_bar_high)) and (close[i] > entry_bar_high)
            hit_time = bars_held >= hold_bars

            if hit_stop or hit_target or hit_time:
                exits[i] = True
                in_position = False
                entry_idx = -1
                entry_price = np.nan
                entry_bar_high = np.nan
                stop_price = np.nan
                bars_held = 0
                continue

        if (not in_position) and entries_arr[i]:
            in_position = True
            entry_idx = i
            entry_price = close[i]
            entry_bar_high = high[i]
            atr_i = atr[i]
            if np.isnan(atr_i):
                stop_price = -np.inf
            else:
                stop_price = entry_price - stop_atr * atr_i
            bars_held = 0

    exits_series = pd.Series(exits, index=df.index)
    return entries, exits_series