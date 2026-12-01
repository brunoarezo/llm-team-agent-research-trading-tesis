import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_mult": (1.2, 4.0, "float"),
    "move_atr": (0.5, 3.0, "float"),
    "atr_lookback": (5, 30, "int"),
    "target_atr": (0.3, 2.5, "float"),
    "max_hold_bars": (2, 20, "int"),
}

# Ventana fija (no libre) para promediar el volumen "del mismo momento de la
# sesión": ~20 ocurrencias equivale a un mes de sesiones en barras de 15min.
_VOL_LOOKBACK = 20

# Límites de la sesión de contado de EE.UU. en minutos desde medianoche.
_SESSION_OPEN_MIN = 9 * 60 + 30      # 09:30
_SESSION_CLOSE_MIN = 16 * 60         # 16:00
_LAST_BAR_MIN = _SESSION_CLOSE_MIN - 15  # 15:45, última barra de 15min antes del cierre


def indicators(df, vol_mult, move_atr, atr_lookback, target_atr, max_hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]
    volume = df["volume"]

    prev_close = close.shift(1)
    true_range = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = true_range.rolling(atr_lookback, min_periods=atr_lookback).mean()

    # Movimiento de la barra en PUNTOS (mismas unidades que el ATR), no en
    # retorno porcentual: comparar un retorno porcentual contra un ATR en
    # puntos es la razón típica por la que este tipo de señal nunca dispara.
    bar_move = close - open_

    # Volumen de tics de la barra frente a la media de las últimas
    # _VOL_LOOKBACK barras EN EL MISMO momento de la sesión (mismo minuto del
    # día), excluyendo la barra actual con shift(1) para no mirar el futuro.
    minutes_of_day = df.index.hour * 60 + df.index.minute
    vol_avg = volume.groupby(minutes_of_day).transform(
        lambda s: s.shift(1).rolling(_VOL_LOOKBACK, min_periods=max(5, _VOL_LOOKBACK // 2)).mean()
    )
    volume_ratio = volume / vol_avg

    bar_range = (high - low).replace(0, np.nan)
    close_pos_in_range = (close - low) / bar_range  # 0 = cierre en el low, 1 = cierre en el high

    return pd.DataFrame(
        {
            "atr": atr,
            "bar_move": bar_move,
            "volume_ratio": volume_ratio,
            "close_pos_in_range": close_pos_in_range,
        },
        index=df.index,
    )


def generate_signals(df, vol_mult, move_atr, atr_lookback, target_atr, max_hold_bars):
    ind = indicators(df, vol_mult, move_atr, atr_lookback, target_atr, max_hold_bars)
    atr = ind["atr"]
    bar_move = ind["bar_move"]
    volume_ratio = ind["volume_ratio"]
    close_pos_in_range = ind["close_pos_in_range"]

    close_vals = df["close"].values
    atr_vals = atr.values
    n = len(df)

    minutes_of_day = (df.index.hour * 60 + df.index.minute).values
    session_mask = (minutes_of_day >= _SESSION_OPEN_MIN) & (minutes_of_day < _SESSION_CLOSE_MIN)
    last_bar_of_session = minutes_of_day == _LAST_BAR_MIN

    cond_a = (volume_ratio > vol_mult).fillna(False).values
    cond_b = (bar_move < (-move_atr * atr)).fillna(False).values
    cond_c = (close_pos_in_range <= (1.0 / 3.0)).fillna(False).values
    valid = atr.notna().values & volume_ratio.notna().values & close_pos_in_range.notna().values

    # No se abre posición en la última barra de la sesión: no quedaría barra
    # siguiente para forzar el cierre intradía.
    entry_candidate = session_mask & (~last_bar_of_session) & cond_a & cond_b & cond_c & valid

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_pos = False
    entry_price = 0.0
    entry_atr = 0.0
    bars_held = 0

    for i in range(n):
        if in_pos:
            bars_held += 1
            target_price = entry_price + target_atr * entry_atr
            hit_target = close_vals[i] >= target_price
            time_up = bars_held >= max_hold_bars
            forced_close = last_bar_of_session[i]
            if hit_target or time_up or forced_close:
                exits[i] = True
                in_pos = False
                entry_price = 0.0
                entry_atr = 0.0
                bars_held = 0
        else:
            if entry_candidate[i]:
                entries[i] = True
                in_pos = True
                entry_price = close_vals[i]
                a = atr_vals[i]
                entry_atr = a if not np.isnan(a) else 0.0
                bars_held = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits