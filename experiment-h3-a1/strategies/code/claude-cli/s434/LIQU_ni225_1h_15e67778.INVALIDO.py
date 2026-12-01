import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "drop_atr": (0.3, 2.0, "float"),
    "vol_ratio_max": (0.5, 1.2, "float"),
    "hold_bars": (1, 6, "int"),
    "atr_len": (10, 50, "int"),
}


def _atr(df, atr_len):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(atr_len, min_periods=atr_len).mean()
    return atr


def _lunch_bar_mask(df):
    # Barra que cubre la pausa del mediodía de Tokio: la que empieza
    # alrededor de las 11:00 local y contiene el intervalo 11:30-12:30.
    # Con timeframe 1h, se identifica por la hora de la barra previa a la
    # reapertura. Usamos la hora del índice: la barra de pausa es la que
    # inicia en la hora 11 (franja que cubre el cierre de mediodía).
    hours = df.index.hour
    return hours == 11


def indicators(df, drop_atr, vol_ratio_max, hold_bars, atr_len):
    close = df["close"]
    open_ = df["open"]
    volume = df["volume"]

    atr = _atr(df, atr_len)

    bar_return = close - open_

    lunch_mask = _lunch_bar_mask(df)

    # Volumen de tics (volume) de la barra de pausa, comparado con su
    # mediana de las últimas 20 ocurrencias de esa misma franja horaria
    # (shift(1) para no incluir la barra actual).
    vol_on_lunch = volume.where(lunch_mask)
    vol_median_20 = vol_on_lunch.shift(1).rolling(20, min_periods=5).median()
    vol_median_20 = vol_median_20.ffill()

    vol_ratio = volume / vol_median_20

    drop_threshold = -drop_atr * atr

    is_anomalous_drop = lunch_mask & (bar_return < drop_threshold)
    is_low_participation = lunch_mask & (vol_ratio < vol_ratio_max)

    lunch_signal = is_anomalous_drop & is_low_participation

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["bar_return"] = bar_return
    out["drop_threshold"] = drop_threshold
    out["vol_ratio"] = vol_ratio
    out["lunch_signal"] = lunch_signal.astype(float)
    out["prev_close_before_pause"] = open_.where(lunch_mask).ffill()
    return out


def generate_signals(df, drop_atr, vol_ratio_max, hold_bars, atr_len):
    ind = indicators(df, drop_atr, vol_ratio_max, hold_bars, atr_len)

    lunch_signal = ind["lunch_signal"].fillna(0).astype(bool)

    # La entrada ocurre en la barra SIGUIENTE a la barra de pausa (la
    # reapertura de la sesión de la tarde), cuando la barra de pausa
    # cumplió la condición de caída anómala + baja participación.
    entries = lunch_signal.shift(1).fillna(False)
    entries = entries & ~entries.shift(1).fillna(False).infer_objects(copy=False).astype(bool)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    close = df["close"]
    # Nivel de referencia: cierre previo a la pausa (apertura de la barra
    # de pausa), capturado en indicators como prev_close_before_pause,
    # ya alineado sin mirar al futuro (ffill de valores pasados).
    reopen_level = ind["prev_close_before_pause"]

    entry_idx = np.flatnonzero(entries.to_numpy())
    for i in entry_idx:
        target_level = reopen_level.iloc[i]
        max_j = min(i + hold_bars, n - 1)
        exited = False
        for j in range(i + 1, max_j + 1):
            if not np.isnan(target_level) and close.iloc[j] >= target_level:
                exits.iloc[j] = True
                exited = True
                break
        if not exited:
            exits.iloc[max_j] = True

    return entries, exits