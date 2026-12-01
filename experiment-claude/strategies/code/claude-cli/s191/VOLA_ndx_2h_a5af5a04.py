import numpy as np
import pandas as pd

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "squeeze_pct": (0.05, 0.35, "float"),
    "ch_n": (5, 40, "int"),
    "vol_mult": (1.0, 3.0, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, atr_n, squeeze_pct, ch_n, vol_mult, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.rolling(atr_n).mean()

    # Percentil del ATR actual dentro de sus últimas 250 barras (ventana causal:
    # cada valor solo usa datos hasta la barra actual, incluida).
    atr_pct_rank = atr.rolling(250).apply(
        lambda x: (x <= x[-1]).mean(), raw=True
    )
    compression = (atr_pct_rank <= squeeze_pct).astype(float)

    # Canal de ruptura: máximo de los ch_n cierres PREVIOS (excluye la barra actual).
    channel_high = close.shift(1).rolling(ch_n).max()

    # Media móvil de cierres usada como salida (usa hasta la barra actual, no futura).
    channel_ma = close.rolling(ch_n).mean()

    # Volumen medio de tics de las ch_n barras previas (excluye la barra actual).
    vol_ma = volume.shift(1).rolling(ch_n).mean()

    out = pd.DataFrame(
        {
            "atr": atr,
            "atr_pct_rank": atr_pct_rank,
            "compression": compression,
            "channel_high": channel_high,
            "channel_ma": channel_ma,
            "vol_ma": vol_ma,
        },
        index=df.index,
    )
    return out


def generate_signals(df, atr_n, squeeze_pct, ch_n, vol_mult, hold_max):
    ind = indicators(df, atr_n, squeeze_pct, ch_n, vol_mult, hold_max)
    close = df["close"]
    volume = df["volume"]

    compression_prev = ind["compression"].shift(1).fillna(0).astype(bool)
    breakout = close > ind["channel_high"]
    vol_confirm = volume > (vol_mult * ind["vol_ma"])

    entries = (compression_prev & breakout & vol_confirm).fillna(False)

    # Salida 1: cierre por debajo de la media móvil del canal.
    exit_ma = (close < ind["channel_ma"]).fillna(False)

    # Salida 2: hold_max barras desde la última entrada (cálculo causal,
    # usando solo el índice posicional de la última entrada observada hasta t).
    n = len(df)
    positions = np.arange(n)
    entry_positions = np.where(entries.values, positions, -1)
    last_entry_pos = pd.Series(entry_positions, index=df.index).replace(
        -1, np.nan
    ).ffill()
    bars_since_entry = positions - last_entry_pos.values
    hold_exit = pd.Series(bars_since_entry >= hold_max, index=df.index)
    hold_exit = hold_exit.where(last_entry_pos.notna(), False).fillna(False)

    exits = (exit_ma | hold_exit).fillna(False)

    return entries, exits