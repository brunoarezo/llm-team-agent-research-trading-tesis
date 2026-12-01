import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_window": (20, 200, "int"),
    "expansion_mult": (1.5, 4.0, "float"),
    "hold_bars": (2, 24, "int"),
    "lower_third": (0.2, 0.5, "float"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr


def indicators(df, atr_window, expansion_mult, hold_bars, lower_third):
    tr = _true_range(df)
    # ATR lenta desplazada una barra: no incluye la barra en curso.
    atr_slow = tr.rolling(window=atr_window, min_periods=atr_window).mean().shift(1)

    expansion_ratio = tr / atr_slow

    rng = df["high"] - df["low"]
    close_pos = (df["close"] - df["low"]) / rng.replace(0, np.nan)

    is_down_bar = df["close"] < df["open"]

    out = pd.DataFrame(index=df.index)
    out["tr"] = tr
    out["atr_slow"] = atr_slow
    out["expansion_ratio"] = expansion_ratio
    out["close_pos"] = close_pos
    out["is_down_bar"] = is_down_bar.astype(float)
    return out


def generate_signals(df, atr_window, expansion_mult, hold_bars, lower_third):
    ind = indicators(df, atr_window, expansion_mult, hold_bars, lower_third)

    expansion_ratio = ind["expansion_ratio"]
    close_pos = ind["close_pos"]
    is_down_bar = ind["is_down_bar"] > 0.5

    entry_condition = (
        (expansion_ratio >= expansion_mult)
        & is_down_bar
        & (close_pos <= lower_third)
    )
    entry_condition = entry_condition.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close = df["close"].values
    cond = entry_condition.values

    in_position = False
    entry_idx = -1
    ref_close = np.nan  # close de la barra previa a la entrada

    for i in range(n):
        if not in_position:
            if cond[i]:
                # Evitar usar datos futuros: la señal se evalúa con info ya
                # disponible en la barra i (cerrada). La entrada se marca en
                # la propia barra i (ejecución asumida al cierre/siguiente
                # apertura por la capa de backtest).
                in_position = True
                entry_idx = i
                ref_close = close[i - 1] if i - 1 >= 0 else np.nan
                entries.iloc[i] = True
        else:
            bars_since_entry = i - entry_idx
            time_exit = bars_since_entry >= hold_bars
            reversal_exit = (not np.isnan(ref_close)) and (close[i] > ref_close)
            if time_exit or reversal_exit:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                ref_close = np.nan

    # Si queda posición abierta al final de la serie, forzar cierre en la
    # última barra disponible.
    if in_position:
        exits.iloc[-1] = True

    return entries, exits