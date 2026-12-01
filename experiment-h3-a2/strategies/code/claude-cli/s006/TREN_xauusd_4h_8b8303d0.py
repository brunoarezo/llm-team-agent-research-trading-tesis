import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback_bars": (200, 500, "int"),   # ventana de momentum (≈12 semanas = 360 barras de 4h)
    "gap_bars": (10, 60, "int"),          # salto entre medición y entrada (≈1 semana = 30 barras)
    "ma_period": (50, 300, "int"),        # media móvil de filtro de tendencia (≈150)
    "atr_period": (10, 60, "int"),        # ATR para el stop trailing (≈30)
    "atr_mult": (1.0, 4.0, "float"),      # múltiplo de ATR para el stop trailing (≈2.5)
}


def indicators(df, lookback_bars, gap_bars, ma_period, atr_period, atr_mult):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    # Retorno log acumulado desde hace (gap_bars + lookback_bars) barras hasta
    # hace gap_bars barras: usa solo información ya conocida en la barra t.
    far_close = close.shift(gap_bars + lookback_bars)
    near_close = close.shift(gap_bars)
    momentum = np.log(near_close / far_close)

    ma = close.rolling(ma_period, min_periods=ma_period).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_period, min_periods=atr_period).mean()

    return pd.DataFrame(
        {
            "momentum": momentum,
            "ma": ma,
            "atr": atr,
        },
        index=df.index,
    )


def generate_signals(df, lookback_bars, gap_bars, ma_period, atr_period, atr_mult):
    ind = indicators(df, lookback_bars, gap_bars, ma_period, atr_period, atr_mult)

    close = df["close"]
    high = df["high"]
    momentum = ind["momentum"]
    ma = ind["ma"]
    atr = ind["atr"]

    # Condición base: momentum con salto positivo y precio sobre la media móvil.
    base_long = (momentum > 0) & (close > ma)
    base_long = base_long.fillna(False)

    base_arr = base_long.to_numpy()
    close_arr = close.to_numpy(dtype=float)
    high_arr = high.to_numpy(dtype=float)
    atr_arr = atr.to_numpy(dtype=float)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    peak = -np.inf

    for i in range(n):
        if not in_position:
            if base_arr[i]:
                entries[i] = True
                in_position = True
                peak = high_arr[i]
        else:
            if high_arr[i] > peak:
                peak = high_arr[i]

            stop_level = peak - atr_mult * atr_arr[i]
            trailing_stop_hit = close_arr[i] < stop_level  # NaN comparisons -> False

            exit_now = (not base_arr[i]) or trailing_stop_hit
            if exit_now:
                exits[i] = True
                in_position = False
                peak = -np.inf

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)

    return entries, exits