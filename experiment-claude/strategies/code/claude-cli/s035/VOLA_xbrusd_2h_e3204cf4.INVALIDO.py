import pandas as pd

PARAM_SPACE = {
    "n_comp": (3, 12, "int"),
    "n_ref": (20, 60, "int"),
    "comp_ratio": (0.3, 0.9, "float"),
    "act_ratio": (1.05, 2.5, "float"),
    "hold_bars": (3, 20, "int"),
}


def indicators(df, n_comp, n_ref, comp_ratio, act_ratio, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    range_rel = (high - low) / close

    range_comp_avg = range_rel.rolling(n_comp, min_periods=n_comp).mean()
    range_ref_median = range_rel.rolling(n_ref, min_periods=n_ref).median()
    range_comp_threshold = comp_ratio * range_ref_median

    vol_comp_avg = volume.rolling(n_comp, min_periods=n_comp).mean()
    vol_ref_avg = volume.rolling(n_ref, min_periods=n_ref).mean()
    vol_act_threshold = act_ratio * vol_ref_avg

    out = pd.DataFrame(index=df.index)
    out["range_rel"] = range_rel
    out["range_comp_avg"] = range_comp_avg
    out["range_ref_median"] = range_ref_median
    out["range_comp_threshold"] = range_comp_threshold
    out["vol_comp_avg"] = vol_comp_avg
    out["vol_ref_avg"] = vol_ref_avg
    out["vol_act_threshold"] = vol_act_threshold
    return out


def generate_signals(df, n_comp, n_ref, comp_ratio, act_ratio, hold_bars):
    ind = indicators(df, n_comp, n_ref, comp_ratio, act_ratio, hold_bars)

    # Rango comprimido: la media de rango_rel de las n_comp últimas barras
    # cae por debajo de una fracción (comp_ratio) de la mediana de referencia.
    compressed = ind["range_comp_avg"] < ind["range_comp_threshold"]

    # Actividad elevada: el volumen medio de esas mismas n_comp barras supera
    # un múltiplo (act_ratio) del volumen medio de referencia.
    active = ind["vol_comp_avg"] > ind["vol_act_threshold"]

    raw_entry = (compressed & active).fillna(False)

    # Ruptura de la compresión: el rango de la barra cerrada supera la
    # mediana de referencia -> la prima ha dejado de devengarse.
    expansion = (ind["range_rel"] > ind["range_ref_median"]).fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    raw_entry_vals = raw_entry.values
    expansion_vals = expansion.values
    n = len(df)

    in_position = False
    bars_in_trade = 0

    for i in range(n):
        if not in_position:
            if raw_entry_vals[i]:
                entries.iloc[i] = True
                in_position = True
                bars_in_trade = 0
        else:
            bars_in_trade += 1
            if expansion_vals[i] or bars_in_trade >= hold_bars:
                exits.iloc[i] = True
                in_position = False
                bars_in_trade = 0

    return entries, exits