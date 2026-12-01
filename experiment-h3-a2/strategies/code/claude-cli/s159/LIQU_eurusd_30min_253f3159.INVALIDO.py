import pandas as pd
import numpy as np

PARAM_SPACE = {
    "pct_tics": (5.0, 40.0, "float"),
    "desp_atr": (1.0, 4.0, "float"),
    "tendencia_n": (20, 150, "int"),
    "hold_bars": (2, 20, "int"),
    "stop_atr": (0.5, 4.0, "float"),
}


def indicators(df, pct_tics, desp_atr, tendencia_n, hold_bars, stop_atr):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]
    volume = df["volume"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(14, min_periods=14).mean()

    # Umbral de volumen de tics "vacío": percentil pct_tics de las últimas 200 barras
    # (incluye la barra actual, información ya disponible al cierre de esta).
    volume_threshold = volume.rolling(200, min_periods=50).quantile(pct_tics / 100.0)

    # Desplazamiento a la baja dentro de la barra, en unidades de precio.
    bar_drop = open_ - close

    # Media de tendencia estructural, calculada con cierres HASTA la barra anterior
    # (excluye el cierre de la barra actual para no dejar que la propia caída
    # arrastre el filtro de tendencia hacia abajo).
    trend_ma = close.rolling(tendencia_n, min_periods=tendencia_n).mean().shift(1)

    stop_distance = stop_atr * atr
    hold_horizon = pd.Series(float(hold_bars), index=df.index)

    out = pd.DataFrame(
        {
            "atr": atr,
            "volume": volume,
            "volume_threshold": volume_threshold,
            "bar_drop": bar_drop,
            "drop_threshold": desp_atr * atr,
            "trend_ma": trend_ma,
            "close": close,
            "stop_distance": stop_distance,
            "hold_horizon": hold_horizon,
        },
        index=df.index,
    )
    return out


def generate_signals(df, pct_tics, desp_atr, tendencia_n, hold_bars, stop_atr):
    ind = indicators(df, pct_tics, desp_atr, tendencia_n, hold_bars, stop_atr)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    # Condición de entrada, evaluada barra a barra sobre datos ya cerrados:
    #  1) libro vacío: volumen de tics por debajo del percentil pct_tics
    #  2) desplazamiento anómalo a la baja: caída de la barra > desp_atr * ATR
    #  3) no comprar en descarga estructural: cierre por encima de la media de tendencia
    entry_cond = (
        (ind["volume"] <= ind["volume_threshold"])
        & (ind["bar_drop"] > ind["drop_threshold"])
        & (ind["close"] > ind["trend_ma"])
        & ind["volume_threshold"].notna()
        & ind["drop_threshold"].notna()
        & ind["trend_ma"].notna()
    )

    opens = df["open"].values
    highs = df["high"].values
    lows = df["low"].values
    closes = df["close"].values
    atr_vals = ind["atr"].values
    entry_cond_vals = entry_cond.values

    n = len(df)
    in_position = False
    entry_idx = -1
    entry_price = np.nan
    target_price = np.nan
    stop_price = np.nan

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            hit_target = highs[i] >= target_price
            hit_stop = lows[i] <= stop_price
            hit_hold = bars_held >= hold_bars
            if i > entry_idx and (hit_target or hit_stop or hit_hold):
                exits.iloc[i] = True
                in_position = False

        if not in_position:
            if entry_cond_vals[i] and not np.isnan(atr_vals[i]):
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                entry_price = closes[i]
                target_price = opens[i]
                stop_price = entry_price - stop_atr * atr_vals[i]

    return entries, exits