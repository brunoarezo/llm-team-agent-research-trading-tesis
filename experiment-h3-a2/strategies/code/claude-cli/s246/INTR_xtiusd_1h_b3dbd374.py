import pandas as pd
import numpy as np

PARAM_SPACE = {
    "entry_hour": (11, 15, "int"),
    "prev_n": (2, 8, "int"),
    "ret_thr": (0.001, 0.02, "float"),
    "hold_bars": (1, 8, "int"),
}


def _prev_block_stats(df, entry_hour, prev_n):
    """
    Para cada barra, si su hora == entry_hour, calcula:
      - r_prev: retorno acumulado del bloque de prev_n barras cerradas
        inmediatamente anterior a esta barra (sin incluirla).
      - prev_high: máximo (high) de ese mismo bloque.
      - prev_range_ok: True si el rango de la última barra del bloque
        previo (high-low) es > 0 (no degenerado).
    Todo se construye desde datos ya cerrados (shift(1) hacia atrás),
    por lo que no usa información futura.
    """
    hours = df.index.hour
    is_entry_hour = hours == entry_hour

    close = df["close"]
    high = df["high"]
    low = df["low"]

    # Retorno acumulado del bloque de prev_n barras cerradas antes de la barra actual:
    # close[t-1] / close[t-prev_n-1] - 1  (bloque = barras t-prev_n ... t-1, todas cerradas)
    close_shift1 = close.shift(1)
    close_shift_prevn1 = close.shift(prev_n + 1)
    r_prev = close_shift1 / close_shift_prevn1 - 1.0

    # Máximo del bloque previo (barras t-prev_n ... t-1), usando solo datos cerrados
    prev_high = high.shift(1).rolling(window=prev_n, min_periods=prev_n).max()

    # Rango de la última barra del bloque previo (barra t-1), no degenerado
    last_block_range = (high.shift(1) - low.shift(1))
    prev_range_ok = last_block_range > 0

    return is_entry_hour, r_prev, prev_high, prev_range_ok


def indicators(df, entry_hour, prev_n, ret_thr, hold_bars):
    is_entry_hour, r_prev, prev_high, prev_range_ok = _prev_block_stats(
        df, entry_hour, prev_n
    )

    out = pd.DataFrame(index=df.index)
    out["is_entry_hour"] = is_entry_hour.astype(float)
    out["r_prev"] = r_prev
    out["prev_high"] = prev_high
    out["prev_range_ok"] = prev_range_ok.astype(float)
    out["ret_thr"] = float(ret_thr)
    out["hold_bars"] = float(hold_bars)
    return out


def generate_signals(df, entry_hour, prev_n, ret_thr, hold_bars):
    ind = indicators(df, entry_hour, prev_n, ret_thr, hold_bars)

    is_entry_hour = ind["is_entry_hour"] > 0.5
    r_prev = ind["r_prev"]
    prev_high = ind["prev_high"]
    prev_range_ok = ind["prev_range_ok"] > 0.5

    valid = r_prev.notna() & prev_high.notna()

    entries = (
        is_entry_hour
        & valid
        & (r_prev < -ret_thr)
        & prev_range_ok
    )
    entries = entries.fillna(False)

    n = len(df)
    entry_idx = np.flatnonzero(entries.to_numpy())

    exits = pd.Series(False, index=df.index)
    close = df["close"]

    for idx in entry_idx:
        # Salida por tiempo: hold_bars barras después de la entrada (barra cerrada)
        time_exit_idx = idx + hold_bars
        if time_exit_idx < n:
            exits.iloc[time_exit_idx] = True

        # Salida anticipada: primer cierre posterior que supere el máximo del bloque previo
        target = prev_high.iloc[idx]
        limit = min(idx + hold_bars, n - 1)
        for j in range(idx + 1, limit + 1):
            if close.iloc[j] > target:
                exits.iloc[j] = True
                break

    return entries, exits