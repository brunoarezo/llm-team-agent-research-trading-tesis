import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "comp_pct": (10.0, 40.0, "float"),
    "ma_n": (10, 100, "int"),
    "expansion_mult": (1.0, 4.0, "float"),
    "hold_max": (3, 30, "int"),
}


def indicators(df, atr_n, comp_pct, ma_n, expansion_mult, hold_max):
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

    atr = tr.rolling(atr_n).mean()

    # Umbral de compresión: percentil comp_pct de la propia distribución del ATR
    # en las últimas 250 barras cerradas (solo pasado, ventana móvil).
    atr_threshold = atr.rolling(250, min_periods=50).quantile(comp_pct / 100.0)

    ma = close.rolling(ma_n).mean()

    # Nivel que marca el tercio inferior del rango de la barra actual.
    lower_third_level = low + 0.33 * (high - low)

    out = pd.DataFrame(
        {
            "tr": tr,
            "atr": atr,
            "atr_threshold": atr_threshold,
            "ma": ma,
            "lower_third_level": lower_third_level,
        },
        index=df.index,
    )
    return out


def generate_signals(df, atr_n, comp_pct, ma_n, expansion_mult, hold_max):
    ind = indicators(df, atr_n, comp_pct, ma_n, expansion_mult, hold_max)
    close = df["close"]

    compression = ind["atr"] < ind["atr_threshold"]
    lower_third = ind["lower_third_level"] >= close
    above_ma = close > ind["ma"]

    raw_entry = (compression & lower_third & above_ma).fillna(False)

    tr_vals = ind["tr"].to_numpy()
    atr_vals = ind["atr"].to_numpy()
    raw_entry_vals = raw_entry.to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_trade = 0
    atr_at_entry = np.nan

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            tr_i = tr_vals[i]
            expansion_hit = (
                not np.isnan(tr_i)
                and not np.isnan(atr_at_entry)
                and tr_i > expansion_mult * atr_at_entry
            )
            time_hit = bars_in_trade >= hold_max
            if expansion_hit or time_hit:
                exits[i] = True
                in_position = False
                bars_in_trade = 0
                atr_at_entry = np.nan
            continue

        if raw_entry_vals[i] and not np.isnan(atr_vals[i]):
            entries[i] = True
            in_position = True
            bars_in_trade = 0
            atr_at_entry = atr_vals[i]

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits