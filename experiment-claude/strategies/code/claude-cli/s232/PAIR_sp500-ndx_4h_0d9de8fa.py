import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ma_long": (60, 300, "int"),      # ventana larga: media y desviación del log-ratio (ancla no estacionaria evitada)
    "z_entry": (1.0, 3.5, "float"),   # umbral en desviaciones de la ventana larga para considerar dislocación
    "vol_short": (5, 40, "int"),      # ventana corta de dispersión reciente del log-ratio
    "vol_long": (60, 300, "int"),     # ventana larga sobre la que se calcula la mediana de esa dispersión (régimen)
    "max_hold": (10, 100, "int"),     # barras máximas en posición antes de forzar el cierre
}


def indicators(df_a, df_b, ma_long, z_entry, vol_short, vol_long, max_hold):
    """
    df_a = sp500, df_b = ndx.
    Devuelve el log-ratio, su media/desviación de largo plazo, el z-score,
    la dispersión corta, la mediana larga de esa dispersión y los regímenes
    de compresión/expansión derivados de ella.
    """
    idx = df_a.index
    close_a = df_a["close"].astype(float)
    close_b = df_b["close"].reindex(idx).astype(float)

    log_ratio = np.log(close_a) - np.log(close_b)

    ma = log_ratio.rolling(window=ma_long, min_periods=ma_long).mean()
    sd = log_ratio.rolling(window=ma_long, min_periods=ma_long).std(ddof=0)
    zscore = (log_ratio - ma) / sd

    disp_short = log_ratio.rolling(window=vol_short, min_periods=vol_short).std(ddof=0)
    disp_median_long = disp_short.rolling(window=vol_long, min_periods=vol_long).median()

    regime_compressed = disp_short < disp_median_long
    regime_expanded = disp_short > (2.0 * disp_median_long)

    out = pd.DataFrame(index=idx)
    out["log_ratio"] = log_ratio
    out["ma_log_ratio"] = ma
    out["sd_log_ratio"] = sd
    out["zscore"] = zscore
    out["disp_short"] = disp_short
    out["disp_median_long"] = disp_median_long
    out["regime_compressed"] = regime_compressed
    out["regime_expanded"] = regime_expanded
    return out


def generate_signals(df_a, df_b, ma_long, z_entry, vol_short, vol_long, max_hold):
    """
    Largo del spread = comprar sp500 (df_a) y vender ndx (df_b).
    Corto del spread = vender sp500 (df_a) y comprar ndx (df_b).
    """
    ind = indicators(df_a, df_b, ma_long, z_entry, vol_short, vol_long, max_hold)
    idx = ind.index

    zscore = ind["zscore"]
    compressed = ind["regime_compressed"].fillna(False)
    expanded = ind["regime_expanded"].fillna(False)

    raw_entry_long = ((zscore < -z_entry) & compressed).fillna(False)
    raw_entry_short = ((zscore > z_entry) & compressed).fillna(False)

    zscore_prev = zscore.shift(1)
    cross_up = ((zscore_prev < 0) & (zscore >= 0)).fillna(False)   # log-ratio vuelve a cruzar su media desde abajo
    cross_down = ((zscore_prev > 0) & (zscore <= 0)).fillna(False)  # log-ratio vuelve a cruzar su media desde arriba

    re_l = raw_entry_long.to_numpy()
    re_s = raw_entry_short.to_numpy()
    cu = cross_up.to_numpy()
    cd = cross_down.to_numpy()
    exp_ = expanded.to_numpy()

    n = len(idx)
    entries_long = np.zeros(n, dtype=bool)
    exits_long = np.zeros(n, dtype=bool)
    entries_short = np.zeros(n, dtype=bool)
    exits_short = np.zeros(n, dtype=bool)

    hold_limit = int(max_hold)
    state = 0          # 0 = plano, 1 = largo del spread, -1 = corto del spread
    entry_bar = -1

    for i in range(n):
        if state == 0:
            if re_l[i]:
                entries_long[i] = True
                state = 1
                entry_bar = i
            elif re_s[i]:
                entries_short[i] = True
                state = -1
                entry_bar = i
        elif state == 1:
            bars_held = i - entry_bar
            if cu[i] or bars_held >= hold_limit or exp_[i]:
                exits_long[i] = True
                state = 0
                entry_bar = -1
        else:  # state == -1
            bars_held = i - entry_bar
            if cd[i] or bars_held >= hold_limit or exp_[i]:
                exits_short[i] = True
                state = 0
                entry_bar = -1

    entries_long = pd.Series(entries_long, index=idx)
    exits_long = pd.Series(exits_long, index=idx)
    entries_short = pd.Series(entries_short, index=idx)
    exits_short = pd.Series(exits_short, index=idx)

    return entries_long, exits_long, entries_short, exits_short