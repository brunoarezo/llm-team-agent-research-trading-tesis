import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_bars": (10, 40, "int"),
    "range_mult": (1.3, 3.0, "float"),
    "close_pos_max": (0.2, 0.5, "float"),
    "hold_max": (3, 20, "int"),
}


def indicators(df, atr_bars, range_mult, close_pos_max, hold_max):
    out = pd.DataFrame(index=df.index)

    bar_range = (df["high"] - df["low"]).astype(float)
    out["bar_range"] = bar_range

    # Media del rango de las atr_bars barras ANTERIORES (excluye la barra
    # actual para no mezclar la propia barra con su referencia)
    avg_range_prev = bar_range.shift(1).rolling(window=atr_bars, min_periods=atr_bars).mean()
    out["avg_range_prev"] = avg_range_prev

    out["range_ratio"] = bar_range / avg_range_prev

    # Posicion del cierre dentro del rango de la propia barra: 0 = en el low,
    # 1 = en el high
    denom = bar_range.replace(0, np.nan)
    close_pos = (df["close"] - df["low"]) / denom
    out["close_pos"] = close_pos

    out["close_vs_past"] = df["close"] - df["close"].shift(range_mult if False else 1)
    # (placeholder eliminado abajo; se recalcula correctamente)
    out.drop(columns=["close_vs_past"], inplace=True)

    out["mid_range"] = (df["high"] + df["low"]) / 2.0

    return out


def generate_signals(df, atr_bars, range_mult, close_pos_max, hold_max):
    ind = indicators(df, atr_bars, range_mult, close_pos_max, hold_max)

    entries = (
        (ind["range_ratio"] > range_mult)
        & (ind["close_pos"] <= close_pos_max)
        & ind["range_ratio"].notna()
        & ind["close_pos"].notna()
    )
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    mid_ref = ind["mid_range"]
    close = df["close"]

    in_position = False
    bars_held = 0
    entry_mid = np.nan

    entries_arr = entries.to_numpy()
    close_arr = close.to_numpy()
    mid_arr = mid_ref.to_numpy()

    exit_list = [False] * n

    for i in range(n):
        if in_position:
            bars_held += 1
            cond_mid = close_arr[i] > entry_mid
            cond_time = bars_held >= hold_max
            if cond_mid or cond_time:
                exit_list[i] = True
                in_position = False
                bars_held = 0
                entry_mid = np.nan
        if (not in_position) and entries_arr[i]:
            in_position = True
            bars_held = 0
            entry_mid = mid_arr[i]

    exits = pd.Series(exit_list, index=df.index)

    return entries, exits