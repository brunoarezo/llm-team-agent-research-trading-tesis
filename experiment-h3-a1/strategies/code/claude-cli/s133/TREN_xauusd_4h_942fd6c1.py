import pandas as pd
import numpy as np

PARAM_SPACE = {
    "slow_ma": (20, 100, "int"),      # SMA que define la tendencia de fondo
    "hh_n": (20, 80, "int"),          # ventana para el máximo de cierre de referencia
    "pull_min": (0.0, 0.02, "float"), # retroceso mínimo exigido (fracción, ej. 0.01 = 1%)
    "pull_max": (0.01, 0.06, "float"),# retroceso máximo permitido (fracción, ej. 0.03 = 3%)
}


def indicators(df, slow_ma, hh_n, pull_min, pull_max):
    close = df["close"]
    open_ = df["open"]

    sma_slow = close.rolling(slow_ma, min_periods=slow_ma).mean()

    # Pendiente de la SMA medida sobre slow_ma/4 barras (mínimo 1 barra)
    slope_n = max(1, slow_ma // 4)
    sma_slope = sma_slow - sma_slow.shift(slope_n)

    # Máximo de cierre de referencia: el mayor cierre de las hh_n barras
    # PREVIAS a la actual (shift(1) evita usar la barra en curso, sin lookahead).
    hh_ref = close.rolling(hh_n, min_periods=hh_n).max().shift(1)

    # Retroceso porcentual del cierre actual respecto a ese máximo de referencia
    pullback_pct = (hh_ref - close) / hh_ref

    bullish_bar = (close - open_)

    out = pd.DataFrame(
        {
            "sma_slow": sma_slow,
            "sma_slope": sma_slope,
            "hh_ref": hh_ref,
            "pullback_pct": pullback_pct,
            "bullish_bar": bullish_bar,
        },
        index=df.index,
    )
    return out


def generate_signals(df, slow_ma, hh_n, pull_min, pull_max):
    close = df["close"]
    open_ = df["open"]

    ind = indicators(df, slow_ma, hh_n, pull_min, pull_max)

    sma_slow = ind["sma_slow"]
    sma_slope = ind["sma_slope"]
    hh_ref = ind["hh_ref"]
    pullback_pct = ind["pullback_pct"]

    # Rango de retroceso robusto ante el orden de los parámetros
    pull_lo = min(pull_min, pull_max)
    pull_hi = max(pull_min, pull_max)

    trend_up = (close > sma_slow) & (sma_slope > 0)

    shallow_pullback = (pullback_pct >= pull_lo) & (pullback_pct <= pull_hi)

    bullish_bar = close > open_

    entries = trend_up & shallow_pullback & bullish_bar
    entries = entries.fillna(False)

    continuation_done = close > hh_ref
    trend_broken = close < sma_slow

    exits = continuation_done | trend_broken
    exits = exits.fillna(False)

    return entries, exits