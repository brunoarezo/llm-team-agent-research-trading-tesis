import pandas as pd
import numpy as np

PARAM_SPACE = {
    "range_n": (5, 40, "int"),
    "range_mult": (1.0, 3.0, "float"),
    "close_pos": (0.5, 0.9, "float"),
    "ma_n": (10, 60, "int"),
    "hold_bars": (1, 24, "int"),
}


def indicators(df, range_n, range_mult, close_pos, ma_n, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    # Rango de cada barra ya cerrada.
    rng = high - low

    # Media del rango de las 'range_n' barras PREVIAS (shift(1) excluye la
    # barra actual, así el propio rango expandido no infla su referencia).
    avg_range = rng.rolling(range_n).mean().shift(1)

    # Posición del cierre dentro del rango de su propia barra (0=low, 1=high).
    safe_hl = rng.replace(0, np.nan)
    close_position = (close - low) / safe_hl

    # Media móvil de referencia de tendencia.
    ma = close.rolling(ma_n).mean()

    out = pd.DataFrame(index=df.index)
    out["range"] = rng
    out["avg_range"] = avg_range
    out["range_ratio"] = rng / avg_range
    out["close_position"] = close_position
    out["ma"] = ma
    out["range_expansion"] = rng > (range_mult * avg_range)
    out["close_below_ma"] = close < ma
    out["close_above_ma"] = close > ma
    return out


def generate_signals(df, range_n, range_mult, close_pos, ma_n, hold_bars):
    ind = indicators(df, range_n, range_mult, close_pos, ma_n, hold_bars)

    close = df["close"].values
    ma_vals = ind["ma"].values
    n = len(df)

    # Señal cruda: expansión de rango + cierre recuperado en el tercio
    # superior + cierre todavía por debajo de la media móvil (se compra
    # debilidad, no continuación alcista extendida).
    raw_entry = (
        ind["range_expansion"].to_numpy()
        & (ind["close_position"].to_numpy() > close_pos)
        & ind["close_below_ma"].to_numpy()
    )

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    exit_deadline = -1

    for i in range(n):
        if in_position:
            ma_i = ma_vals[i]
            hit_target = (not np.isnan(ma_i)) and (close[i] > ma_i)
            if i >= exit_deadline or hit_target:
                exits[i] = True
                in_position = False
            continue

        if raw_entry[i]:
            entries[i] = True
            in_position = True
            exit_deadline = min(i + hold_bars, n - 1)

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits