import pandas as pd
import numpy as np

# ---------------------------------------------------------------------------
# Compra del retroceso somero en tendencia alcista (GBPUSD 4h)
#
# Entrada: close > SMA(trend_n) Y el máximo de las últimas donchian_n barras
#          se alcanzó hace pocas barras (recencia fija interna, no libre,
#          porque ya se agotó el cupo de 5 parámetros con los que sí cambian
#          el resultado) Y close está entre pull_min y pull_max ATR(14) por
#          debajo de ese máximo. Se decide con la barra t-1 y se ejecuta en
#          la barra t (entrada en la barra siguiente).
# Salida:  close supera el máximo de referencia fijado en la entrada, O
#          close < SMA(trend_n), O han pasado max_hold barras desde la
#          entrada.
# ---------------------------------------------------------------------------

PARAM_SPACE = {
    "trend_n": (10, 60, "int"),
    "donchian_n": (10, 60, "int"),
    "pull_min": (0.0, 1.0, "float"),
    "pull_max": (0.5, 3.0, "float"),
    "max_hold": (5, 60, "int"),
}

_ATR_N = 14          # ATR fijo, tal como especifica la idea (ATR(14))
_RECENCY_BARS = 3    # "hace no más de N barras": constante interna, no libre


def _true_range(df):
    prev_close = df["close"].shift(1)
    hl = df["high"] - df["low"]
    hc = (df["high"] - prev_close).abs()
    lc = (df["low"] - prev_close).abs()
    return pd.concat([hl, hc, lc], axis=1).max(axis=1)


def indicators(df, trend_n, donchian_n, pull_min, pull_max, max_hold):
    close = df["close"]
    high = df["high"]

    sma_trend = close.rolling(trend_n, min_periods=trend_n).mean()

    tr = _true_range(df)
    atr14 = tr.rolling(_ATR_N, min_periods=_ATR_N).mean()

    donchian_max = high.rolling(donchian_n, min_periods=donchian_n).max()

    # posición (0 = más antigua del ventanal, donchian_n-1 = barra actual)
    # del valor máximo dentro de la ventana, sin mirar al futuro (ventana
    # trailing, calculada únicamente con datos hasta la barra actual).
    pos_of_max = high.rolling(donchian_n, min_periods=donchian_n).apply(
        lambda x: np.argmax(x), raw=True
    )
    bars_since_max = (donchian_n - 1) - pos_of_max

    pullback_atr = (donchian_max - close) / atr14

    out = pd.DataFrame(index=df.index)
    out["sma_trend"] = sma_trend
    out["atr14"] = atr14
    out["donchian_max"] = donchian_max
    out["bars_since_max"] = bars_since_max
    out["pullback_atr"] = pullback_atr
    return out


def generate_signals(df, trend_n, donchian_n, pull_min, pull_max, max_hold):
    ind = indicators(df, trend_n, donchian_n, pull_min, pull_max, max_hold)
    close = df["close"]

    sma_trend = ind["sma_trend"]
    donchian_max = ind["donchian_max"]
    bars_since_max = ind["bars_since_max"]
    pullback_atr = ind["pullback_atr"]

    # condición de entrada evaluada con la información disponible en cada
    # barra (sin mirar al futuro); se ejecuta una barra después.
    raw_entry = (
        (close > sma_trend)
        & (bars_since_max <= _RECENCY_BARS)
        & (pullback_atr >= pull_min)
        & (pullback_atr <= pull_max)
    ).fillna(False)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    close_vals = close.to_numpy()
    sma_vals = sma_trend.to_numpy()
    donchian_vals = donchian_max.to_numpy()
    raw_entry_vals = raw_entry.to_numpy()

    in_position = False
    ref_max = np.nan
    bars_held = 0

    for t in range(1, n):
        if not in_position:
            # decisión tomada con datos de la barra anterior (t-1),
            # ejecutada en la barra actual (t) -> "entrada en la barra
            # siguiente".
            if raw_entry_vals[t - 1]:
                ref_val = donchian_vals[t - 1]
                if not np.isnan(ref_val):
                    entries[t] = True
                    in_position = True
                    ref_max = ref_val
                    bars_held = 0
        else:
            bars_held += 1
            c = close_vals[t]
            s = sma_vals[t]
            exit_now = False
            if not np.isnan(c) and not np.isnan(ref_max) and c > ref_max:
                exit_now = True
            if not np.isnan(c) and not np.isnan(s) and c < s:
                exit_now = True
            if bars_held >= max_hold:
                exit_now = True
            if exit_now:
                exits[t] = True
                in_position = False
                ref_max = np.nan
                bars_held = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits