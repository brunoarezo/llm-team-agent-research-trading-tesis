import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n": (10, 60, "int"),
    "p_hi": (2, 6, "int"),
    "p_out": (2, 4, "int"),
}


def _rolling_nth_highest(series, window, p):
    # p-esimo valor mas alto dentro de la ventana (p=1 -> maximo)
    def _nth_high(arr):
        if np.isnan(arr).any():
            return np.nan
        k = len(arr) - p
        if k < 0:
            return np.nan
        part = np.partition(arr, k)
        return part[k]

    return series.rolling(window=window, min_periods=window).apply(_nth_high, raw=True)


def _rolling_nth_lowest(series, window, p):
    # p-esimo valor mas bajo dentro de la ventana (p=1 -> minimo)
    def _nth_low(arr):
        if np.isnan(arr).any():
            return np.nan
        k = p - 1
        if k >= len(arr):
            return np.nan
        part = np.partition(arr, k)
        return part[k]

    return series.rolling(window=window, min_periods=window).apply(_nth_low, raw=True)


def indicators(df, n, p_hi, p_out):
    m = max(1, round(n / 3))

    high_shifted = df["high"].shift(1)
    low_shifted = df["low"].shift(1)

    nivel_entrada = _rolling_nth_highest(high_shifted, n, p_hi)
    nivel_salida = _rolling_nth_lowest(low_shifted, m, p_out)

    out = pd.DataFrame(index=df.index)
    out["nivel_entrada_hi"] = nivel_entrada
    out["nivel_salida_lo"] = nivel_salida
    out["close"] = df["close"]
    return out


def generate_signals(df, n, p_hi, p_out):
    m = max(1, round(n / 3))
    ciclo = 5 * n

    ind = indicators(df, n, p_hi, p_out)
    nivel_entrada = ind["nivel_entrada_hi"]
    nivel_salida = ind["nivel_salida_lo"]
    close = df["close"]

    # Barra de las 00:00 del broker: no se abren entradas ahi (se descartan)
    is_midnight = df.index.hour == 0

    raw_entry = (close > nivel_entrada) & nivel_entrada.notna()
    entry_allowed = raw_entry & (~is_midnight)

    raw_exit_rule = (close < nivel_salida) & nivel_salida.notna()

    n_bars = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    pending_exit = False  # salida disparada en 00:00, pendiente para la barra siguiente

    for i in range(n_bars):
        if not in_position:
            if pending_exit:
                # no deberia ocurrir estando fuera, pero por seguridad se limpia
                pending_exit = False
            if entry_allowed.iloc[i]:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
        else:
            # si habia una salida pendiente de la barra anterior (cayo en 00:00), ejecutar ahora
            if pending_exit:
                exits.iloc[i] = True
                in_position = False
                pending_exit = False
                entry_idx = -1
                continue

            bars_held = i - entry_idx
            exit_by_time = bars_held >= ciclo
            exit_by_rule = bool(raw_exit_rule.iloc[i])
            should_exit = exit_by_rule or exit_by_time

            if should_exit:
                if is_midnight[i]:
                    # se difiere la ejecucion al cierre de la barra siguiente
                    pending_exit = True
                else:
                    exits.iloc[i] = True
                    in_position = False
                    entry_idx = -1

    return entries, exits