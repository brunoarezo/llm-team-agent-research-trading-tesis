import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_bars": (10, 45, "int"),
    "spike_mult": (1.5, 3.5, "float"),
    "close_top_pct": (0.5, 0.9, "float"),
    "ma_bars": (30, 130, "int"),
    "hold_max": (6, 30, "int"),
}


def indicators(df, atr_bars, spike_mult, close_top_pct, ma_bars, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)

    # ATR calculado hasta dos barras atrás (excluye la barra de la propia expansion)
    atr_lagged = tr.rolling(atr_bars).mean().shift(2)

    # Rango verdadero de la barra previa
    tr_prev = tr.shift(1)

    # Ratio de expansion materializado en la barra previa
    expansion_ratio = tr_prev / atr_lagged

    # Posicion del cierre dentro del rango high-low de la barra previa
    range_hl_prev = (high - low).shift(1)
    close_pos_prev = (close.shift(1) - low.shift(1)) / range_hl_prev.replace(0, np.nan)

    ma = close.rolling(ma_bars).mean()
    ma_prev = ma.shift(1)

    close_below_ma_prev = close.shift(1) - ma_prev

    low_of_spike_bar = low.shift(1)

    out = pd.DataFrame(index=df.index)
    out["tr"] = tr
    out["atr_lagged"] = atr_lagged
    out["expansion_ratio"] = expansion_ratio
    out["close_pos_prev"] = close_pos_prev
    out["ma"] = ma
    out["close_below_ma_prev"] = close_below_ma_prev
    out["low_of_spike_bar"] = low_of_spike_bar
    return out


def generate_signals(df, atr_bars, spike_mult, close_top_pct, ma_bars, hold_max):
    ind = indicators(df, atr_bars, spike_mult, close_top_pct, ma_bars, hold_max)
    close = df["close"]

    cond_spike = ind["expansion_ratio"] > spike_mult
    cond_close_top = ind["close_pos_prev"] >= close_top_pct
    cond_below_ma = ind["close_below_ma_prev"] < 0

    entry_signal = cond_spike & cond_close_top & cond_below_ma
    entry_signal = entry_signal.fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0
    spike_low = np.nan

    entry_arr = entry_signal.values
    close_arr = close.values
    ma_arr = ind["ma"].values
    spike_low_arr = ind["low_of_spike_bar"].values

    entries_arr = np.zeros(len(df), dtype=bool)
    exits_arr = np.zeros(len(df), dtype=bool)

    for i in range(len(df)):
        if not in_position:
            if entry_arr[i]:
                entries_arr[i] = True
                in_position = True
                bars_held = 0
                spike_low = spike_low_arr[i]
        else:
            bars_held += 1
            ma_val = ma_arr[i]
            c = close_arr[i]
            exit_now = False
            if not np.isnan(ma_val) and c > ma_val:
                exit_now = True
            if not np.isnan(spike_low) and c < spike_low:
                exit_now = True
            if bars_held >= hold_max:
                exit_now = True
            if exit_now:
                exits_arr[i] = True
                in_position = False
                bars_held = 0
                spike_low = np.nan

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits