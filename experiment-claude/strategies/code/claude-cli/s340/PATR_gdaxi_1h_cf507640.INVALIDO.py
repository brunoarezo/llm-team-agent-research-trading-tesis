import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_cierre": (14, 16, "int"),
    "pos_rango": (0.05, 0.4, "float"),
    "ma_len": (5, 30, "int"),
    "hold_bars": (8, 20, "int"),
    "take_atr": (0.5, 3.0, "float"),
    "stop_atr": (0.5, 3.0, "float"),
}


def _session_id(index):
    # Un id de sesión europea por día (fecha calendario de la barra).
    return pd.Series(index.date, index=index)


def indicators(df, hora_cierre, pos_rango, ma_len, hold_bars, take_atr, stop_atr):
    idx = df.index
    session = _session_id(idx)

    # Máximo y mínimo intradía acumulados dentro de cada sesión, solo con
    # información hasta la barra actual (sin mirar el futuro de la sesión).
    grp = df.groupby(session)
    running_high = grp["high"].cummax()
    running_low = grp["low"].cummin()
    running_range = running_high - running_low

    # Posición del cierre actual dentro del rango acumulado hasta ahora.
    close_pos = (df["close"] - running_low) / running_range.replace(0, np.nan)

    # ATR de 24 barras (Wilder simplificado con media móvil), solo pasado.
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(24, min_periods=24).mean()

    # Media móvil del cierre de sesión (último cierre disponible por sesión,
    # tomado con el cierre de la barra anterior para no usar la sesión en curso).
    # Marcamos el último cierre de cada sesión conocido hasta el momento:
    # usamos el cierre de la última barra vista de cada sesión (shift(1) global
    # para evitar look-ahead) y luego una media móvil sobre esos cierres de sesión.
    session_last_close = grp["close"].transform("last")
    # session_last_close en tiempo real usaría el futuro de la sesión; en su
    # lugar construimos la serie de cierres de sesión ya finalizados:
    is_hour_close = idx.hour == hora_cierre
    session_close_series = df["close"].where(is_hour_close)
    session_close_series = session_close_series.ffill()
    # Media móvil de los últimos ma_len cierres de sesión distintos, calculada
    # sólo con cierres de sesión ya confirmados y desplazada una barra para
    # evitar usar el propio cierre de la sesión actual antes de tiempo.
    ma_session_close = session_close_series.shift(1).rolling(ma_len, min_periods=ma_len).mean()

    out = pd.DataFrame({
        "running_high": running_high,
        "running_low": running_low,
        "running_range": running_range,
        "close_pos": close_pos,
        "atr": atr,
        "session_close_series": session_close_series,
        "ma_session_close": ma_session_close,
    }, index=idx)
    return out


def generate_signals(df, hora_cierre, pos_rango, ma_len, hold_bars, take_atr, stop_atr):
    idx = df.index
    ind = indicators(df, hora_cierre, pos_rango, ma_len, hold_bars, take_atr, stop_atr)

    n = len(df)
    entries = pd.Series(False, index=idx)
    exits = pd.Series(False, index=idx)

    is_last_bar_of_hour = idx.hour == hora_cierre
    is_business_day = idx.dayofweek < 5

    weak_close = ind["close_pos"] <= pos_rango
    # Filtro estructural: el cierre de la sesión previa (ya conocido, sin
    # look-ahead porque usamos shift(1) dentro de ma_session_close y aquí
    # comparamos contra el último cierre de sesión confirmado antes de esta
    # barra) está por encima de su media móvil.
    prev_session_close = ind["session_close_series"].shift(1)
    trend_filter = prev_session_close > ind["ma_session_close"]

    setup = is_last_bar_of_hour & is_business_day & weak_close & trend_filter & ind["atr"].notna()

    entry_price = np.full(n, np.nan)
    stop_price = np.full(n, np.nan)
    take_price = np.full(n, np.nan)
    exit_target_idx = np.full(n, -1, dtype=int)

    close_vals = df["close"].values
    atr_vals = ind["atr"].values
    setup_vals = setup.values

    in_position = False
    entry_i = -1
    entry_c = np.nan
    entry_atr = np.nan
    exit_i_planned = -1

    for i in range(n):
        if in_position:
            ret = close_vals[i] - entry_c
            hit_take = ret >= take_atr * entry_atr
            hit_stop = ret <= -stop_atr * entry_atr
            time_exit = i >= exit_i_planned
            if hit_take or hit_stop or time_exit:
                exits.iloc[i] = True
                in_position = False
        if not in_position and setup_vals[i]:
            entries.iloc[i] = True
            in_position = True
            entry_i = i
            entry_c = close_vals[i]
            entry_atr = atr_vals[i]
            exit_i_planned = min(i + hold_bars, n - 1)

    return entries, exits