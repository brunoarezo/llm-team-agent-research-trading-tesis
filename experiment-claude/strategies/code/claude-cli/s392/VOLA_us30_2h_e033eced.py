import pandas as pd
import numpy as np

PARAM_SPACE = {
    "trend_len": (30, 220, "int"),
    "range_len": (10, 60, "int"),
    "contract_mult": (0.4, 1.0, "float"),
    "hold_bars": (2, 20, "int"),
}


def indicators(df, trend_len, range_len, contract_mult, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_trend = close.rolling(trend_len).mean()
    bar_range = high - low
    avg_range = bar_range.rolling(range_len).mean()

    range_ratio = bar_range / avg_range
    close_pos_in_range = (close - low) / (high - low)

    out = pd.DataFrame(index=df.index)
    out["sma_trend"] = sma_trend
    out["bar_range"] = bar_range
    out["avg_range"] = avg_range
    out["range_ratio"] = range_ratio
    out["close_pos_in_range"] = close_pos_in_range
    out["contract_threshold"] = contract_mult
    return out


def generate_signals(df, trend_len, range_len, contract_mult, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_trend = close.rolling(trend_len).mean()
    bar_range = high - low
    avg_range = bar_range.rolling(range_len).mean()
    range_ratio = bar_range / avg_range
    close_pos_in_range = (close - low) / (high - low)

    # Usar únicamente barras ya cerradas: la barra actual (en formación) no
    # participa en la decisión, por lo que desplazamos una barra hacia
    # adelante todo lo que se evalúa en "la última barra cerrada".
    last_closed_range_ratio = range_ratio.shift(1)
    prev_closed_range_ratio = range_ratio.shift(2)
    last_closed_close_pos = close_pos_in_range.shift(1)
    last_closed_close = close.shift(1)
    last_closed_sma_trend = sma_trend.shift(1)

    trend_up = last_closed_close > last_closed_sma_trend

    contraction_1 = last_closed_range_ratio < contract_mult
    contraction_2 = prev_closed_range_ratio < contract_mult
    two_contractions = contraction_1 & contraction_2

    firm_close = last_closed_close_pos > (2.0 / 3.0)

    entries = trend_up & two_contractions & firm_close
    entries = entries.fillna(False)

    # Salida: pérdida de tendencia primaria (con datos ya cerrados) o
    # cumplimiento de hold_bars en posición, contado desde que la señal de
    # entrada quedó disponible (una barra después de generarse la entrada,
    # para no usar la propia barra de entrada antes de que exista).
    trend_lost = close < sma_trend
    trend_lost = trend_lost.fillna(False)

    exits = pd.Series(False, index=df.index)
    entry_positions = np.flatnonzero(entries.to_numpy())
    trend_lost_arr = trend_lost.to_numpy()
    n = len(df)

    for pos in entry_positions:
        exit_by_time = pos + hold_bars
        exit_idx = None
        limit = min(exit_by_time, n - 1)
        for i in range(pos + 1, limit + 1):
            if trend_lost_arr[i]:
                exit_idx = i
                break
        if exit_idx is None:
            exit_idx = exit_by_time
        if exit_idx < n:
            exits.iloc[exit_idx] = True

    return entries, exits