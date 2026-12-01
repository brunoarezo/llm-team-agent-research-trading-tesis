import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_high": (10, 60, "int"),
    "n_recent": (1, 15, "int"),
    "k_atr": (0.2, 2.5, "float"),
    "n_atr": (5, 30, "int"),
    "n_trend": (10, 80, "int"),
}


def _bars_since_max(window):
    idx_max = np.argmax(window)
    return len(window) - 1 - idx_max


def indicators(df, n_high, n_recent, k_atr, n_atr, n_trend):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    # Máximo reciente (sobre barras cerradas, incluyendo la actual ya cerrada)
    recent_high = high.rolling(n_high).max()

    # Barras transcurridas desde que se marcó ese máximo dentro de la ventana
    bars_since_max = high.rolling(n_high).apply(_bars_since_max, raw=True)

    # ATR clásico (True Range suavizado con media simple)
    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = true_range.rolling(n_atr).mean()

    # Distancia del cierre al máximo reciente (retroceso en precio)
    dist_to_high = recent_high - close

    # Filtro de tendencia: SMA por encima de su valor de n_trend/2 barras atrás
    sma = close.rolling(n_trend).mean()
    shift_n = max(1, n_trend // 2)
    sma_ref = sma.shift(shift_n)
    trend_diff = sma - sma_ref

    out = pd.DataFrame(
        {
            "recent_high": recent_high,
            "bars_since_max": bars_since_max,
            "atr": atr,
            "dist_to_high": dist_to_high,
            "sma": sma,
            "sma_ref": sma_ref,
            "trend_diff": trend_diff,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_high, n_recent, k_atr, n_atr, n_trend):
    ind = indicators(df, n_high, n_recent, k_atr, n_atr, n_trend)

    recent_high = ind["recent_high"].to_numpy()
    bars_since_max = ind["bars_since_max"].to_numpy()
    atr = ind["atr"].to_numpy()
    dist_to_high = ind["dist_to_high"].to_numpy()
    trend_ok = (ind["trend_diff"] > 0).to_numpy()
    close = df["close"].to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    # Tiempo máximo de permanencia: no más allá de la ventana que define
    # el propio máximo reciente, para no operar sobre una referencia obsoleta.
    hold_max = n_high

    in_position = False
    ref_high = np.nan
    bars_in_trade = 0

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            valid_atr = not np.isnan(atr[i])
            hit_continuation = close[i] > ref_high
            hit_invalidation = valid_atr and (close[i] < ref_high - 2.0 * k_atr * atr[i])
            hit_timeout = bars_in_trade >= hold_max

            if hit_continuation or hit_invalidation or hit_timeout:
                exits[i] = True
                in_position = False
                ref_high = np.nan
                bars_in_trade = 0
        else:
            valid = (
                not np.isnan(recent_high[i])
                and not np.isnan(bars_since_max[i])
                and not np.isnan(atr[i])
            )
            if valid:
                cond_recent = bars_since_max[i] <= n_recent
                cond_shallow = 0.0 < dist_to_high[i] < k_atr * atr[i]
                cond_trend = bool(trend_ok[i])

                if cond_recent and cond_shallow and cond_trend:
                    entries[i] = True
                    in_position = True
                    ref_high = recent_high[i]
                    bars_in_trade = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits