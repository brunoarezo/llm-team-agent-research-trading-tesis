import pandas as pd
import numpy as np

PARAM_SPACE = {
    "drop_bars": (3, 20, "int"),
    "drop_pct": (1.0, 8.0, "float"),
    "tick_decay": (0.2, 0.9, "float"),
    "recover_frac": (0.2, 0.9, "float"),
    "hold_max": (4, 40, "int"),
}


def indicators(df, drop_bars, drop_pct, tick_decay, recover_frac, hold_max):
    close = df["close"]
    open_ = df["open"]
    low = df["low"]
    volume = df["volume"]

    # Precio de referencia: cierre drop_bars barras atrás (inicio de la ventana de caída)
    ref_price = close.shift(drop_bars)

    # Caída acumulada en % respecto al inicio de la ventana, medida en la barra actual (cerrada)
    cum_drop_pct = (close - ref_price) / ref_price * 100.0

    # Mínimo (low) dentro de la ventana que va desde drop_bars barras atrás hasta la barra actual
    window_low = low.rolling(drop_bars + 1, min_periods=drop_bars + 1).min()

    # Pico de volumen de tics dentro de las drop_bars barras PREVIAS a la actual (no incluye la actual)
    vol_peak = volume.shift(1).rolling(drop_bars, min_periods=drop_bars).max()

    # Ratio de volumen actual respecto al pico previo: valor continuo que expone el "agotamiento" del flujo
    vol_ratio = volume / vol_peak

    # Barra de alivio: cuánto cerró por encima de su propia apertura
    relief = close - open_

    # Objetivo de recuperación de precio (continuo), útil para depurar la salida
    recover_target = window_low + recover_frac * (ref_price - window_low)

    out = pd.DataFrame(
        {
            "ref_price": ref_price,
            "cum_drop_pct": cum_drop_pct,
            "window_low": window_low,
            "vol_peak": vol_peak,
            "vol_ratio": vol_ratio,
            "relief": relief,
            "recover_target": recover_target,
        },
        index=df.index,
    )
    return out


def generate_signals(df, drop_bars, drop_pct, tick_decay, recover_frac, hold_max):
    ind = indicators(df, drop_bars, drop_pct, tick_decay, recover_frac, hold_max)
    close = df["close"]
    open_ = df["open"]

    cond_drop = ind["cum_drop_pct"] < -drop_pct
    cond_vol_decay = ind["vol_ratio"] < tick_decay
    cond_relief = close > open_

    entry_signal = (cond_drop & cond_vol_decay & cond_relief).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    window_low_vals = ind["window_low"].to_numpy()
    ref_price_vals = ind["ref_price"].to_numpy()
    close_vals = close.to_numpy()
    entry_signal_vals = entry_signal.to_numpy()

    in_position = False
    entry_pos = -1
    anchor_low = np.nan
    anchor_ref = np.nan

    for i in range(n):
        if not in_position:
            if entry_signal_vals[i]:
                entries.iloc[i] = True
                in_position = True
                entry_pos = i
                anchor_low = window_low_vals[i]
                anchor_ref = ref_price_vals[i]
        else:
            bars_held = i - entry_pos
            target = anchor_low + recover_frac * (anchor_ref - anchor_low)
            reached_target = (not np.isnan(target)) and (close_vals[i] >= target)
            timed_out = bars_held >= hold_max
            if reached_target or timed_out:
                exits.iloc[i] = True
                in_position = False

    return entries, exits