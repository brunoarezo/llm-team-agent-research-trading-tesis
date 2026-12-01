import numpy as np
import pandas as pd

PARAM_SPACE = {
    "trend_ma": (20, 300, "int"),
    "max_hold": (3, 40, "int"),
    "min_sweep_pct": (0.0, 0.5, "float"),
    "stop_buffer_pct": (0.0, 1.0, "float"),
}


def indicators(df, trend_ma, max_hold, min_sweep_pct, stop_buffer_pct):
    # max_hold y stop_buffer_pct no participan en el cálculo de estos
    # indicadores continuos (afectan a la gestión de la salida en
    # generate_signals), pero se declaran para cumplir el contrato.
    day = df.index.normalize()

    daily_low = df["low"].groupby(day).min().sort_index()
    daily_high = df["high"].groupby(day).max().sort_index()

    # Estadísticos de la sesión anterior ya cerrada: se obtienen desplazando
    # una fila la serie diaria (una fila = una sesión completa) y mapeando
    # ese valor a todas las barras de la sesión siguiente. No usa nada de la
    # sesión en curso ni de sesiones futuras.
    prev_daily_low = daily_low.shift(1)
    prev_daily_high = daily_high.shift(1)

    low_prev_session = pd.Series(day.map(prev_daily_low), index=df.index)
    high_prev_session = pd.Series(day.map(prev_daily_high), index=df.index)

    sma_trend = df["close"].rolling(window=trend_ma, min_periods=trend_ma).mean()

    sweep_depth_pct = (low_prev_session - df["low"]) / low_prev_session * 100.0

    out = pd.DataFrame(
        {
            "low_prev_session": low_prev_session,
            "high_prev_session": high_prev_session,
            "sma_trend": sma_trend,
            "sweep_depth_pct": sweep_depth_pct,
        },
        index=df.index,
    )
    return out


def generate_signals(df, trend_ma, max_hold, min_sweep_pct, stop_buffer_pct):
    ind = indicators(df, trend_ma, max_hold, min_sweep_pct, stop_buffer_pct)

    low_prev_session = ind["low_prev_session"]
    high_prev_session = ind["high_prev_session"]
    sma_trend = ind["sma_trend"]
    sweep_depth_pct = ind["sweep_depth_pct"]

    # Condiciones del barrido, medidas todas sobre la barra ya cerrada:
    # (1) el low perfora el mínimo de la sesión previa,
    # (2) el close recupera ese nivel dentro de la misma barra,
    # (3) el close está por encima de la media larga (filtro de régimen),
    # (4) la perforación tiene profundidad mínima (filtra ruido de un tick).
    swept_and_recovered = (df["low"] < low_prev_session) & (df["close"] > low_prev_session)
    regime_ok = df["close"] > sma_trend
    depth_ok = sweep_depth_pct >= min_sweep_pct

    signal = (swept_and_recovered & regime_ok & depth_ok).fillna(False).to_numpy()

    close_arr = df["close"].to_numpy(dtype=float)
    low_arr = df["low"].to_numpy(dtype=float)
    target_high_arr = high_prev_session.to_numpy(dtype=float)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_low = np.nan
    target_high = np.nan
    invalidation_level = np.nan
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            exit_now = False

            # (a) objetivo: recolocación de inventario hacia el máximo de
            #     la sesión que fue barrida.
            if close_arr[i] > target_high:
                exit_now = True
            # (b) invalidación: el flujo no era mecánico, el precio pierde
            #     el low de la propia barra de entrada (con un pequeño
            #     margen para no saltar por ruido de un tick).
            elif close_arr[i] < invalidation_level:
                exit_now = True
            # (c) tiempo máximo en la operación.
            elif bars_held >= max_hold:
                exit_now = True

            if exit_now:
                exits[i] = True
                in_position = False
        else:
            if signal[i] and not np.isnan(target_high_arr[i]):
                entries[i] = True
                in_position = True
                entry_low = low_arr[i]
                target_high = target_high_arr[i]
                invalidation_level = entry_low * (1.0 - stop_buffer_pct / 100.0)
                bars_held = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits