import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_window": (5, 30, "int"),
    "rank_window": (50, 300, "int"),
    "squeeze_pct": (0.05, 0.5, "float"),
    "range_window": (5, 50, "int"),
    "target_atr": (0.5, 5.0, "float"),
}


def indicators(df, atr_window, rank_window, squeeze_pct, range_window, target_atr):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    # True Range causal (usa solo el cierre anterior y el rango de la barra actual)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.rolling(atr_window).mean()

    # Percentil causal del ATR actual dentro de las últimas rank_window barras
    # (incluye la barra actual, no mira hacia adelante)
    atr_percentile = atr.rolling(rank_window).apply(
        lambda x: (x <= x[-1]).mean(), raw=True
    )

    squeeze = (atr_percentile <= squeeze_pct).astype(float)

    # Máximo de las range_window barras previas a la actual (no incluye la actual)
    breakout_level = high.rolling(range_window).max().shift(1)

    out = pd.DataFrame(
        {
            "atr": atr,
            "atr_percentile": atr_percentile,
            "squeeze": squeeze,
            "breakout_level": breakout_level,
        },
        index=df.index,
    )
    return out


def generate_signals(df, atr_window, rank_window, squeeze_pct, range_window, target_atr):
    ind = indicators(df, atr_window, rank_window, squeeze_pct, range_window, target_atr)

    close = df["close"]
    high = df["high"]
    atr = ind["atr"]
    level = ind["breakout_level"]

    # Compresión confirmada en la barra anterior a la ruptura (causal)
    squeeze_prev = ind["squeeze"].shift(1).fillna(0).astype(bool)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    # Límite temporal de la operación: constante fija de gestión de riesgo
    # (~2 sesiones de trading en barras de 1h), no es un parámetro libre porque
    # no forma parte de la tesis de la estrategia, solo evita posiciones eternas.
    max_bars = 48

    in_position = False
    entry_idx = -1
    entry_price = np.nan
    entry_atr = np.nan
    broken_level = np.nan

    close_vals = close.values
    high_vals = high.values
    level_vals = level.values
    atr_vals = atr.values
    squeeze_prev_vals = squeeze_prev.values

    for i in range(n):
        if not in_position:
            lvl = level_vals[i]
            a = atr_vals[i]
            if (
                squeeze_prev_vals[i]
                and not np.isnan(lvl)
                and not np.isnan(a)
                and close_vals[i] > lvl
            ):
                entries.iat[i] = True
                in_position = True
                entry_idx = i
                entry_price = close_vals[i]
                entry_atr = a
                broken_level = lvl
        else:
            bars_elapsed = i - entry_idx
            target_price = entry_price + target_atr * entry_atr
            hit_target = high_vals[i] >= target_price
            fail = close_vals[i] < broken_level
            timeout = bars_elapsed >= max_bars

            if hit_target or fail or timeout:
                exits.iat[i] = True
                in_position = False
                entry_idx = -1
                entry_price = np.nan
                entry_atr = np.nan
                broken_level = np.nan

    return entries, exits