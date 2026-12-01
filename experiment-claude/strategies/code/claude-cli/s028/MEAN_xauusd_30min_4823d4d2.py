import pandas as pd
import numpy as np

PARAM_SPACE = {
    "mult_rango": (1.0, 3.0, "float"),
    "n_rango": (5, 30, "int"),
    "ratio_mecha": (0.3, 0.7, "float"),
    "n_min": (5, 30, "int"),
    "hold_bars": (3, 20, "int"),
}


def indicators(df, mult_rango, n_rango, ratio_mecha, n_min, hold_bars):
    high = df["high"]
    low = df["low"]
    open_ = df["open"]
    close = df["close"]

    rango = high - low
    rango_safe = rango.replace(0, np.nan)

    mecha_inf = np.minimum(open_, close) - low
    cuerpo_pos = (close - low) / rango_safe

    # promedio del rango de las n_rango barras PREVIAS (excluye la barra actual)
    avg_rango = rango.rolling(window=n_rango, min_periods=n_rango).mean().shift(1)
    ratio_mecha_inf = mecha_inf / rango_safe

    # minimo del low en las ultimas n_min barras, incluyendo la actual (causal)
    low_min_n = low.rolling(window=n_min, min_periods=n_min).min()

    out = pd.DataFrame(index=df.index)
    out["rango"] = rango
    out["avg_rango"] = avg_rango
    out["mecha_inf"] = mecha_inf
    out["ratio_mecha_inf"] = ratio_mecha_inf
    out["cuerpo_pos"] = cuerpo_pos
    out["low_min_n"] = low_min_n
    return out


def generate_signals(df, mult_rango, n_rango, ratio_mecha, n_min, hold_bars):
    ind = indicators(df, mult_rango, n_rango, ratio_mecha, n_min, hold_bars)

    rango_expandido = ind["rango"] > (mult_rango * ind["avg_rango"])
    mecha_larga = ind["ratio_mecha_inf"] > ratio_mecha
    cierre_alto = ind["cuerpo_pos"] > 0.66
    low_es_minimo = df["low"] <= ind["low_min_n"]

    setup = (rango_expandido & mecha_larga & cierre_alto & low_es_minimo).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close_arr = df["close"].values
    high_arr = df["high"].values
    low_arr = df["low"].values
    setup_arr = setup.values

    in_position = False
    entry_high = np.nan
    entry_low = np.nan
    bars_in_trade = 0

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            hit_target = close_arr[i] > entry_high
            hit_stop = close_arr[i] < entry_low
            time_out = bars_in_trade >= hold_bars
            if hit_target or hit_stop or time_out:
                exits.iloc[i] = True
                in_position = False
                entry_high = np.nan
                entry_low = np.nan
                bars_in_trade = 0
        elif setup_arr[i]:
            entries.iloc[i] = True
            in_position = True
            entry_high = high_arr[i]
            entry_low = low_arr[i]
            bars_in_trade = 0

    return entries, exits