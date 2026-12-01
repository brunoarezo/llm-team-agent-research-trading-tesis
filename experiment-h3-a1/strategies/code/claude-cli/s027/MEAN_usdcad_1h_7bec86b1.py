import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_atr": (5, 30, "int"),
    "n_rango": (5, 50, "int"),
    "k_ext": (0.5, 3.0, "float"),
    "hold_bars": (5, 60, "int"),
}


def indicators(df, n_atr, n_rango, k_ext, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    # ATR causal (True Range clásico, usando el cierre previo)
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(n_atr).mean()

    # Mínimo de las n_rango barras PREVIAS a la actual (excluye la barra en curso)
    prev_range_min = low.shift(1).rolling(n_rango).min()

    # Distancia (en unidades de ATR) a la que el cierre queda por debajo de ese mínimo
    ext_distance_atr = (prev_range_min - close) / atr.replace(0, np.nan)

    # Posición del cierre dentro del rango de su propia barra: 0 = mínimo, 1 = máximo
    bar_range = (high - low).replace(0, np.nan)
    close_position_in_range = (close - low) / bar_range

    # Volumen de tics relativo a la mediana de las últimas n_rango barras
    vol_median = volume.rolling(n_rango).median().replace(0, np.nan)
    vol_ratio = volume / vol_median

    # Punto medio del rango de cada barra (se usa como referencia de salida)
    bar_mid = (high + low) / 2.0

    out = pd.DataFrame(
        {
            "atr": atr,
            "prev_range_min": prev_range_min,
            "ext_distance_atr": ext_distance_atr,
            "close_position_in_range": close_position_in_range,
            "vol_ratio": vol_ratio,
            "bar_mid": bar_mid,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_atr, n_rango, k_ext, hold_bars):
    ind = indicators(df, n_atr, n_rango, k_ext, hold_bars)
    close = df["close"]

    cond_ext = ind["ext_distance_atr"] > k_ext
    cond_weak_close = ind["close_position_in_range"] <= (1.0 / 3.0)
    cond_volume = ind["vol_ratio"] > 1.0

    raw_entry = (cond_ext & cond_weak_close & cond_volume).fillna(False)

    bar_mid_vals = ind["bar_mid"].values
    close_vals = close.values
    entry_signal_vals = raw_entry.values

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_bar_idx = -1
    entry_mid = np.nan

    for i in range(n):
        if in_position:
            bars_held = i - entry_bar_idx
            reverted = (not np.isnan(entry_mid)) and (close_vals[i] >= entry_mid)
            timed_out = bars_held >= hold_bars
            if reverted or timed_out:
                exits.iloc[i] = True
                in_position = False
                entry_bar_idx = -1
                entry_mid = np.nan
                continue

        if (not in_position) and entry_signal_vals[i]:
            entries.iloc[i] = True
            in_position = True
            entry_bar_idx = i
            entry_mid = bar_mid_vals[i]

    return entries, exits