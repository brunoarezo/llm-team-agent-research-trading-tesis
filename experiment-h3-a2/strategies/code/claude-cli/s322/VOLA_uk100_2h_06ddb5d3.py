import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "spike_k": (1.2, 3.0, "float"),
    "ctx_n": (10, 60, "int"),
    "hold_bars": (2, 20, "int"),
    "stop_atr": (1.0, 4.0, "float"),
}


def indicators(df, atr_n, spike_k, ctx_n, hold_bars, stop_atr):
    eps = 1e-9
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

    close_prev = close.shift(1)
    tr = pd.concat(
        [
            (high - low).abs(),
            (high - close_prev).abs(),
            (low - close_prev).abs(),
        ],
        axis=1,
    ).max(axis=1)

    # ATR calculado hasta la barra anterior (sin usar la propia tr actual)
    atr_prev = tr.shift(1).rolling(window=atr_n, min_periods=atr_n).mean()

    spike_ratio = tr / (atr_prev + eps)

    close_position = (close - low) / (high - low + eps)

    ctx_sma = close.rolling(window=ctx_n, min_periods=ctx_n).mean()

    out = pd.DataFrame(index=df.index)
    out["tr"] = tr
    out["atr_prev"] = atr_prev
    out["spike_ratio"] = spike_ratio
    out["close_position"] = close_position
    out["ctx_sma"] = ctx_sma
    out["down_bar"] = (close < open_).astype(float)
    out["below_ctx"] = (close < ctx_sma).astype(float)

    return out


def generate_signals(df, atr_n, spike_k, ctx_n, hold_bars, stop_atr):
    eps = 1e-9
    ind = indicators(df, atr_n, spike_k, ctx_n, hold_bars, stop_atr)

    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]
    n = len(df)

    capitulation = (
        (ind["spike_ratio"] > spike_k)
        & (close < open_)
        & (ind["close_position"] < 0.3)
        & (close < ind["ctx_sma"])
    )
    capitulation = capitulation.fillna(False)

    # Entrada en la apertura de la barra siguiente: desplazamos la señal
    entry_signal = capitulation.shift(1).fillna(False)

    atr_prev_arr = ind["atr_prev"].to_numpy()
    entry_signal_arr = entry_signal.to_numpy()
    high_arr = high.to_numpy()
    low_arr = low.to_numpy()
    close_arr = close.to_numpy()

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_bar_idx = -1
    entry_price = np.nan
    entry_bar_high = np.nan
    atr_at_entry = np.nan

    for i in range(n):
        if not in_position:
            if entry_signal_arr[i] and not np.isnan(atr_prev_arr[i]):
                # la señal de capitulación se detectó en la barra anterior;
                # el máximo de "la barra de entrada" es el máximo de esa
                # barra de señal (barra i-1), y el ATR usado es el
                # calculado hasta esa misma barra anterior.
                in_position = True
                entry_bar_idx = i
                entry_price = close_arr[i]
                entry_bar_high = high_arr[i - 1] if i - 1 >= 0 else high_arr[i]
                atr_at_entry = atr_prev_arr[i]
                entries[i] = True
        else:
            bars_held = i - entry_bar_idx
            cond_a = close_arr[i] > entry_bar_high
            cond_b = bars_held >= hold_bars
            cond_c = (
                not np.isnan(atr_at_entry)
                and close_arr[i] < entry_price - stop_atr * atr_at_entry
            )
            if cond_a or cond_b or cond_c:
                exits[i] = True
                in_position = False
                entry_bar_idx = -1
                entry_price = np.nan
                entry_bar_high = np.nan
                atr_at_entry = np.nan

    entries = pd.Series(entries, index=df.index, dtype=bool)
    exits = pd.Series(exits, index=df.index, dtype=bool)

    return entries, exits