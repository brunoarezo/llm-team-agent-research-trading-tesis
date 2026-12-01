import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_comp": (5, 30, "int"),
    "comp_ratio": (0.4, 0.95, "float"),
    "target_atr": (0.5, 4.0, "float"),
    "hold_bars": (5, 60, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr


def indicators(df, n_comp, comp_ratio, target_atr, hold_bars):
    tr = _true_range(df)

    atr_corto = tr.rolling(window=n_comp, min_periods=n_comp).mean()
    atr_largo = tr.rolling(window=100, min_periods=100).mean()

    is_compression = atr_corto < (comp_ratio * atr_largo)

    # Canal de compresión: máximo y mínimo de las n_comp barras PREVIAS,
    # sin incluir la barra en curso.
    channel_high = df["high"].rolling(window=n_comp, min_periods=n_comp).max().shift(1)
    channel_low = df["low"].rolling(window=n_comp, min_periods=n_comp).min().shift(1)

    out = pd.DataFrame(index=df.index)
    out["atr_corto"] = atr_corto
    out["atr_largo"] = atr_largo
    out["is_compression"] = is_compression.astype(float)
    out["channel_high"] = channel_high
    out["channel_low"] = channel_low

    return out


def generate_signals(df, n_comp, comp_ratio, target_atr, hold_bars):
    ind = indicators(df, n_comp, comp_ratio, target_atr, hold_bars)

    atr_largo = ind["atr_largo"]
    is_compression = ind["is_compression"] > 0.5
    channel_high = ind["channel_high"]
    channel_low = ind["channel_low"]

    close = df["close"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    valid = channel_high.notna() & channel_low.notna() & atr_largo.notna()

    # Señal de entrada cruda: en compresión (evaluada con datos ya cerrados
    # hasta la barra anterior, salvo el propio cierre que confirma el quiebre)
    # y cierre actual por encima del máximo del canal previo.
    raw_entry = valid & is_compression & (close > channel_high)

    in_position = False
    entry_price = np.nan
    entry_idx = -1
    target_price = np.nan
    stop_level = np.nan

    close_vals = close.values
    high_vals = df["high"].values
    low_vals = df["low"].values
    raw_entry_vals = raw_entry.values
    channel_low_vals = channel_low.values
    atr_largo_vals = atr_largo.values

    for i in range(n):
        if not in_position:
            if raw_entry_vals[i]:
                in_position = True
                entry_price = close_vals[i]
                entry_idx = i
                target_price = entry_price + target_atr * atr_largo_vals[i]
                stop_level = channel_low_vals[i]
                entries.iloc[i] = True
        else:
            bars_held = i - entry_idx
            hit_target = high_vals[i] >= target_price
            hit_stop = close_vals[i] < stop_level
            time_up = bars_held >= hold_bars

            if hit_target or hit_stop or time_up:
                exits.iloc[i] = True
                in_position = False
                entry_price = np.nan
                entry_idx = -1
                target_price = np.nan
                stop_level = np.nan

    return entries, exits