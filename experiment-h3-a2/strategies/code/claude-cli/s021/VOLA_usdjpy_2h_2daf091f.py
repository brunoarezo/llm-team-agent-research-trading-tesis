import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_atr": (5, 30, "int"),
    "n_ventana": (60, 250, "int"),
    "p_bajo": (0.05, 0.35, "float"),
    "p_alto": (0.65, 0.95, "float"),
    "hold_bars": (5, 60, "int"),
}


def _pct_rank_last(x):
    # Percentil (0-1) del ultimo valor de la ventana respecto a toda la
    # ventana (incluyendose a si mismo). Solo usa datos de la ventana
    # actual, que por construccion de rolling() son pasados/actuales.
    last = x[-1]
    return (x <= last).mean()


def indicators(df, n_atr, n_ventana, p_bajo, p_alto, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

    atr = true_range.rolling(n_atr, min_periods=n_atr).mean()
    close_mean = close.rolling(n_atr, min_periods=n_atr).mean()

    atr_pct_rank = atr.rolling(n_ventana, min_periods=n_ventana).apply(
        _pct_rank_last, raw=True
    )

    out = pd.DataFrame(index=df.index)
    out["true_range"] = true_range
    out["atr"] = atr
    out["close_mean"] = close_mean
    out["atr_pct_rank"] = atr_pct_rank
    return out


def generate_signals(df, n_atr, n_ventana, p_bajo, p_alto, hold_bars):
    ind = indicators(df, n_atr, n_ventana, p_bajo, p_alto, hold_bars)

    close = df["close"]
    atr_pct_rank = ind["atr_pct_rank"]
    close_mean = ind["close_mean"]

    # Regimen tranquilo: rango comprimido respecto a su propia distribucion
    # reciente, evitando comprar dentro de un colapso (cierre por encima de
    # su media de n_atr barras).
    cond_entry_raw = (atr_pct_rank < p_bajo) & (close > close_mean)
    cond_entry_raw = cond_entry_raw.fillna(False)

    # Expansion de rango: la volatilidad realizada se dispara.
    cond_exit_vol = atr_pct_rank > p_alto
    cond_exit_vol = cond_exit_vol.fillna(False)

    n = len(df)
    entry_arr = cond_entry_raw.to_numpy()
    exit_vol_arr = cond_exit_vol.to_numpy()

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_position = 0

    for i in range(n):
        if not in_position:
            if entry_arr[i]:
                entries[i] = True
                in_position = True
                bars_in_position = 0
        else:
            bars_in_position += 1
            if exit_vol_arr[i] or bars_in_position >= hold_bars:
                exits[i] = True
                in_position = False

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s