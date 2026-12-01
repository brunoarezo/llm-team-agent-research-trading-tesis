import pandas as pd

PARAM_SPACE = {
    "ma_lb": (10, 60, "int"),
    "tr_k": (0.8, 2.5, "float"),
    "max_hold": (5, 40, "int"),
}


def indicators(df, ma_lb, tr_k, max_hold):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    prev_close = close.shift(1)

    # Rango verdadero (True Range) de la barra actual, causal.
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    # Media móvil del cierre (incluye la barra cerrada actual, sin mirar al futuro).
    ma_close = close.rolling(ma_lb, min_periods=ma_lb).mean()

    # ATR y volumen medio calculados con barras PREVIAS (shift(1)) para no
    # comparar la barra actual contra un promedio que ya la incluye.
    atr = tr.shift(1).rolling(ma_lb, min_periods=ma_lb).mean()
    vol_ma = volume.shift(1).rolling(ma_lb, min_periods=ma_lb).mean()

    out = pd.DataFrame(
        {
            "true_range": tr,
            "atr": atr,
            "tr_threshold": tr_k * atr,
            "ma_close": ma_close,
            "vol_ma": vol_ma,
        },
        index=df.index,
    )
    return out


def generate_signals(df, ma_lb, tr_k, max_hold):
    ind = indicators(df, ma_lb, tr_k, max_hold)
    close = df["close"]
    volume = df["volume"]

    entries_raw = (
        (close > ind["ma_close"])
        & (ind["true_range"] > ind["tr_threshold"])
        & (volume > ind["vol_ma"])
    ).fillna(False)

    exit_ma = (close < ind["ma_close"]).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            if exit_ma.iloc[i] or bars_held >= max_hold:
                exits.iloc[i] = True
                in_position = False
                bars_held = 0
        else:
            if entries_raw.iloc[i]:
                entries.iloc[i] = True
                in_position = True
                bars_held = 0

    return entries, exits