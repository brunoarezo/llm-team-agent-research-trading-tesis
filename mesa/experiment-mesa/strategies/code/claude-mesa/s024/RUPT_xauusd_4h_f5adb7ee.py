import pandas as pd
import numpy as np

PARAM_SPACE = {
    "comp_thr": (0.3, 0.95, "float"),
    "buf_atr": (0.1, 0.5, "float"),
    "k": (3, 8, "int"),
    "hold_bars": (2, 4, "int"),
}


def indicators(df, comp_thr, buf_atr, k, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    bar_range = high - low

    # Amplitud media de las ultimas 100 barras cerradas hasta la actual inclusive
    amp_100 = bar_range.rolling(window=100, min_periods=100).mean()

    # Bloque B: k barras inmediatamente anteriores a la barra actual (excluye la actual)
    block_high = high.shift(1).rolling(window=k, min_periods=k).max()
    block_range_mean = bar_range.shift(1).rolling(window=k, min_periods=k).mean()

    comp_threshold_level = comp_thr * amp_100
    buffer_level = buf_atr * amp_100
    breakout_level = block_high + buffer_level

    is_compressed = block_range_mean <= comp_threshold_level
    breaks_out = close > breakout_level

    out = pd.DataFrame(index=df.index)
    out["bar_range"] = bar_range
    out["amp_100"] = amp_100
    out["block_high"] = block_high
    out["block_range_mean"] = block_range_mean
    out["comp_threshold_level"] = comp_threshold_level
    out["buffer_level"] = buffer_level
    out["breakout_level"] = breakout_level
    out["is_compressed"] = is_compressed.astype(float)
    out["breaks_out"] = breaks_out.astype(float)

    return out


def generate_signals(df, comp_thr, buf_atr, k, hold_bars):
    idx = df.index
    n = len(df)

    ind = indicators(df, comp_thr, buf_atr, k, hold_bars)

    hour = pd.Series(idx, index=idx).apply(lambda t: t.hour if hasattr(t, "hour") else pd.Timestamp(t).hour)
    is_decision_hour = hour.isin([12, 16])

    has_block = ind["block_range_mean"].notna() & ind["amp_100"].notna()

    entry_signal = (
        is_decision_hour
        & has_block
        & (ind["is_compressed"] > 0.5)
        & (ind["breaks_out"] > 0.5)
    )

    entries = pd.Series(False, index=idx)
    exits = pd.Series(False, index=idx)

    in_position = False
    entry_pos = -1

    hour_arr = hour.values
    entry_signal_arr = entry_signal.values

    for i in range(n):
        if not in_position:
            if entry_signal_arr[i]:
                entries.iloc[i] = True
                in_position = True
                entry_pos = i
        else:
            target_pos = entry_pos + hold_bars
            if target_pos >= n:
                # no hay barra suficiente para cerrar dentro de los datos;
                # se mantiene abierta hasta que exista la barra
                continue
            # evaluar desde la barra siguiente a la de entrada en adelante
            if i >= entry_pos + 1 and i >= target_pos:
                exit_pos = target_pos
                # si la barra de salida es hora 00:00, se ejecuta en la siguiente
                if hour_arr[exit_pos] == 0 and exit_pos + 1 < n:
                    exit_pos = exit_pos + 1
                if i == exit_pos:
                    exits.iloc[i] = True
                    in_position = False
                    entry_pos = -1
                elif i > exit_pos:
                    # por si se salto la barra exacta (no deberia pasar normalmente)
                    exits.iloc[i] = True
                    in_position = False
                    entry_pos = -1

    return entries, exits