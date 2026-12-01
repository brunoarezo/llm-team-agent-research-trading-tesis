import pandas as pd
import numpy as np

PARAM_SPACE = {
    "comp_n": (5, 20, "int"),
    "comp_pct": (10.0, 50.0, "float"),
    "breakout_n": (10, 60, "int"),
    "exit_ma": (10, 40, "int"),
    "trail_atr": (1.5, 5.0, "float"),
}


def indicators(df, comp_n, comp_pct, breakout_n, exit_ma, trail_atr):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    # Rango de compresión: máximo-mínimo de las últimas comp_n barras (incluye la actual, cerrada)
    range_n = high.rolling(comp_n).max() - low.rolling(comp_n).min()

    # Percentil relativo del rango actual dentro de las últimas 200 barras (solo pasado)
    def _pct_rank(x):
        last = x[-1]
        return (x < last).sum() / len(x) * 100.0

    range_pctrank = range_n.rolling(200, min_periods=50).apply(_pct_rank, raw=True)

    # Máximo de las breakout_n barras PREVIAS (excluye la actual)
    prior_high = high.shift(1).rolling(breakout_n).max()

    # Media móvil de volumen (tics) de 20 barras, sobre volumen pasado y actual (barra cerrada)
    vol_ma20 = volume.rolling(20).mean()

    # Media móvil de salida sobre el cierre
    exit_ma_series = close.rolling(exit_ma).mean()

    # ATR(14) clásico
    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr14 = tr.rolling(14).mean()

    out = pd.DataFrame({
        "range_n": range_n,
        "range_pctrank": range_pctrank,
        "prior_high": prior_high,
        "vol_ma20": vol_ma20,
        "exit_ma": exit_ma_series,
        "atr14": atr14,
    }, index=df.index)
    return out


def generate_signals(df, comp_n, comp_pct, breakout_n, exit_ma, trail_atr):
    close = df["close"]
    volume = df["volume"]

    ind = indicators(df, comp_n, comp_pct, breakout_n, exit_ma, trail_atr)

    is_compressed = ind["range_pctrank"] <= comp_pct
    breaks_high = close > ind["prior_high"]
    vol_confirm = volume > ind["vol_ma20"]

    entries = (is_compressed & breaks_high & vol_confirm).fillna(False)

    # Salida por cruce bajista de la media móvil de salida
    exit_ma_signal = close < ind["exit_ma"]

    # Trailing stop basado en ATR desde el máximo alcanzado tras la entrada.
    # Se calcula de forma secuencial y solo con información pasada/actual.
    n = len(df)
    entries_arr = entries.to_numpy()
    exit_ma_arr = exit_ma_signal.to_numpy()
    close_arr = close.to_numpy()
    atr_arr = ind["atr14"].to_numpy()

    exits_arr = np.zeros(n, dtype=bool)
    in_position = False
    running_max = -np.inf

    for i in range(n):
        if in_position:
            if close_arr[i] > running_max:
                running_max = close_arr[i]

            atr_val = atr_arr[i]
            trail_hit = (
                not np.isnan(atr_val)
                and (running_max - close_arr[i]) >= trail_atr * atr_val
            )
            ma_hit = bool(exit_ma_arr[i]) if not np.isnan(atr_arr[i]) or True else False
            ma_hit = bool(exit_ma_arr[i]) and not pd.isna(ind["exit_ma"].iloc[i])

            if trail_hit or ma_hit:
                exits_arr[i] = True
                in_position = False
                running_max = -np.inf
            continue

        if entries_arr[i]:
            in_position = True
            running_max = close_arr[i]

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits