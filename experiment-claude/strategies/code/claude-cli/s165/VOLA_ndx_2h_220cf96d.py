import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_atr": (5, 30, "int"),
    "n_percentil": (200, 800, "int"),
    "pct_compresion": (10.0, 35.0, "float"),
    "k_rango": (5, 25, "int"),
    "objetivo_atr": (1.0, 3.5, "float"),
}


def indicators(df, n_atr, n_percentil, pct_compresion, k_rango, objetivo_atr):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.ewm(alpha=1.0 / n_atr, adjust=False, min_periods=n_atr).mean()
    rango_rel = atr / close

    umbral_compresion = rango_rel.rolling(
        window=n_percentil, min_periods=n_percentil
    ).quantile(pct_compresion / 100.0)

    compresion_prev = (rango_rel.shift(1) <= umbral_compresion.shift(1)).astype(float)

    techo_rango = high.rolling(window=k_rango, min_periods=k_rango).max().shift(1)

    sma200 = close.rolling(window=200, min_periods=200).mean()

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["rango_rel"] = rango_rel
    out["umbral_compresion"] = umbral_compresion
    out["compresion_prev"] = compresion_prev
    out["techo_rango"] = techo_rango
    out["sma200"] = sma200
    return out


def generate_signals(df, n_atr, n_percentil, pct_compresion, k_rango, objetivo_atr):
    ind = indicators(df, n_atr, n_percentil, pct_compresion, k_rango, objetivo_atr)

    close = df["close"]
    atr = ind["atr"]
    compresion_prev = ind["compresion_prev"] > 0.5
    techo_rango = ind["techo_rango"]
    sma200 = ind["sma200"]

    ruptura = close > techo_rango
    filtro_tendencia = close > sma200

    entries_raw = compresion_prev & ruptura & filtro_tendencia
    entries_raw = entries_raw.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    stop_atr = 1.2
    hold_max = 24

    close_vals = close.values
    atr_vals = atr.values
    entries_raw_vals = entries_raw.values

    in_position = False
    entry_price = np.nan
    entry_atr = np.nan
    bars_in_trade = 0

    for i in range(n):
        if not in_position:
            if entries_raw_vals[i] and not np.isnan(atr_vals[i]):
                in_position = True
                entry_price = close_vals[i]
                entry_atr = atr_vals[i]
                bars_in_trade = 0
                entries.iloc[i] = True
        else:
            bars_in_trade += 1
            precio_objetivo = entry_price + objetivo_atr * entry_atr
            precio_stop = entry_price - stop_atr * entry_atr
            c = close_vals[i]

            hit_target = c >= precio_objetivo
            hit_stop = c <= precio_stop
            hit_time = bars_in_trade >= hold_max

            if hit_target or hit_stop or hit_time:
                exits.iloc[i] = True
                in_position = False
                entry_price = np.nan
                entry_atr = np.nan
                bars_in_trade = 0

    return entries, exits