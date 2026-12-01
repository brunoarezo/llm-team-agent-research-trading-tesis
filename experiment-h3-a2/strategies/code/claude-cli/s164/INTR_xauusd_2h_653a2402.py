import pandas as pd
import numpy as np

# ATR lookback fijo (no es un parámetro libre: no cambia el mecanismo,
# solo suaviza la medida de volatilidad usada como filtro/stop).
ATR_N = 14

PARAM_SPACE = {
    "hora_bloque": (0, 23, "int"),     # hora UTC (aprox.) del bloque de entrada Asia->Londres
    "pos_cierre": (0.1, 0.6, "float"), # umbral de "cierre en tramo inferior" del rango de la barra previa
    "vol_max": (1.0, 4.0, "float"),    # rango verdadero previo <= vol_max * ATR -> excluye pánico
    "hold_bars": (1, 6, "int"),        # barras de 2h que se mantiene la posición
    "stop_atr": (0.5, 4.0, "float"),   # stop de protección en múltiplos de ATR
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def _nearest_grid_hour(df, hora_bloque):
    # Las barras de 2h no siempre empiezan exactamente en la hora entera
    # solicitada por el parámetro; se ancla a la hora de inicio de barra
    # más cercana que realmente existe en el índice (info estructural de
    # calendario, no precio futuro), para que el parámetro sea efectivo
    # en todo su rango.
    available_hours = sorted(pd.Index(df.index.hour).unique().tolist())
    target = int(round(hora_bloque)) % 24
    if not available_hours:
        return target
    return min(
        available_hours,
        key=lambda h: min(abs(h - target), 24 - abs(h - target)),
    )


def indicators(df, hora_bloque, pos_cierre, vol_max, hold_bars, stop_atr):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

    tr = _true_range(df)
    atr = tr.rolling(ATR_N, min_periods=ATR_N).mean()

    bar_return = close - open_
    rng = (high - low).replace(0.0, np.nan)
    close_pos_in_range = (close - low) / rng
    tr_atr_ratio = tr / atr.replace(0.0, np.nan)

    target_hour = _nearest_grid_hour(df, hora_bloque)
    is_target_hour = (df.index.hour == target_hour).astype(float)

    out = pd.DataFrame(index=df.index)
    out["true_range"] = tr
    out["atr"] = atr
    out["bar_return"] = bar_return
    out["close_pos_in_range"] = close_pos_in_range
    out["tr_atr_ratio"] = tr_atr_ratio
    out["is_target_hour"] = is_target_hour
    return out


def generate_signals(df, hora_bloque, pos_cierre, vol_max, hold_bars, stop_atr):
    ind = indicators(df, hora_bloque, pos_cierre, vol_max, hold_bars, stop_atr)

    # Condiciones evaluadas sobre la barra PREVIA ya cerrada (shift(1)),
    # comprobadas en la apertura de la barra objetivo (barra actual).
    prev_return = ind["bar_return"].shift(1)
    prev_close_pos = ind["close_pos_in_range"].shift(1)
    prev_tr_atr_ratio = ind["tr_atr_ratio"].shift(1)
    is_target_hour = ind["is_target_hour"] > 0.5

    candidate = (
        is_target_hour
        & (prev_return < 0)
        & (prev_close_pos < pos_cierre)
        & (prev_tr_atr_ratio <= vol_max)
    )
    candidate = candidate.fillna(False).to_numpy()

    # ATR conocido con la barra previa ya cerrada, disponible en la
    # apertura de la barra de entrada -> se usa como referencia del stop.
    atr_ref = ind["atr"].shift(1).to_numpy()

    open_arr = df["open"].to_numpy()
    close_arr = df["close"].to_numpy()
    n = len(df)

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_price = np.nan
    stop_level = np.nan
    bars_held = 0

    for i in range(n):
        was_in_position = in_position

        if was_in_position:
            bars_held += 1
            hit_stop = (not np.isnan(stop_level)) and (close_arr[i] <= stop_level)
            hit_time = bars_held >= hold_bars
            if hit_stop or hit_time:
                exits[i] = True
                in_position = False
                entry_price = np.nan
                stop_level = np.nan
                bars_held = 0

        if (not was_in_position) and candidate[i]:
            entries[i] = True
            in_position = True
            entry_price = open_arr[i]
            atr_val = atr_ref[i]
            if np.isnan(atr_val):
                stop_level = -np.inf
            else:
                stop_level = entry_price - stop_atr * atr_val
            bars_held = 0

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s