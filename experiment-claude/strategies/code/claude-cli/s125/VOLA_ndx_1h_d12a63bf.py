import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_comp": (15, 50, "int"),        # barras de la ventana de compresión / breakout / ATR
    "comp_pct": (10.0, 40.0, "float"),  # percentil (sobre 250 barras) que define "compresión"
    "exp_exit": (0.3, 1.2, "float"),    # múltiplo del TR medio desde la entrada para salir por agotamiento
    "stop_atr": (1.0, 4.0, "float"),    # múltiplo del ATR de entrada para el stop
    "hold_max": (10, 80, "int"),        # barras máximas en posición
}


def _true_range(df):
    high = df["high"]
    low = df["low"]
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr


def indicators(df, n_comp, comp_pct, exp_exit, stop_atr, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    tr = _true_range(df)

    # ATR de n_comp barras (incluye la barra actual, usa solo pasado+presente)
    atr_n = tr.rolling(n_comp, min_periods=n_comp).mean()

    # rango de las n_comp barras ANTERIORES a la actual (no incluye la barra actual)
    max_high_n = high.rolling(n_comp, min_periods=n_comp).max()
    min_low_n = low.rolling(n_comp, min_periods=n_comp).min()
    rango_n_prev = (max_high_n - min_low_n).shift(1)
    max_high_n_prev = max_high_n.shift(1)

    # percentil de la propia distribución de rango_n_prev sobre las últimas 250 barras (trailing)
    q = float(comp_pct) / 100.0
    umbral_pct = rango_n_prev.rolling(250, min_periods=max(50, n_comp * 2)).quantile(q)

    compresion_estado = (rango_n_prev < umbral_pct).astype(float)

    out = pd.DataFrame(index=df.index)
    out["true_range"] = tr
    out["atr_n"] = atr_n
    out["rango_n_prev"] = rango_n_prev
    out["max_high_n_prev"] = max_high_n_prev
    out["umbral_percentil"] = umbral_pct
    out["compresion_estado"] = compresion_estado
    out["exp_exit_umbral"] = float(exp_exit)
    out["stop_atr_mult"] = float(stop_atr)
    out["hold_max_barras"] = float(hold_max)
    return out


def generate_signals(df, n_comp, comp_pct, exp_exit, stop_atr, hold_max):
    ind = indicators(df, n_comp, comp_pct, exp_exit, stop_atr, hold_max)

    close = df["close"].to_numpy()
    tr = ind["true_range"].to_numpy()
    atr_n = ind["atr_n"].to_numpy()
    max_high_n_prev = ind["max_high_n_prev"].to_numpy()
    compresion_estado = ind["compresion_estado"].to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    # estado de compresión "vigente en la barra previa" -> desplazar una posición más
    estado_prev_bar = np.concatenate(([np.nan], compresion_estado[:-1]))

    in_position = False
    entry_price = np.nan
    entry_atr = np.nan
    bars_since_entry = 0
    tr_sum_since_entry = 0.0

    for i in range(n):
        if not in_position:
            cond_estado = estado_prev_bar[i] == 1.0
            cond_breakout = (not np.isnan(max_high_n_prev[i])) and close[i] > max_high_n_prev[i]
            if cond_estado and cond_breakout and not np.isnan(atr_n[i]):
                entries[i] = True
                in_position = True
                entry_price = close[i]
                entry_atr = atr_n[i]
                bars_since_entry = 1
                tr_sum_since_entry = tr[i] if not np.isnan(tr[i]) else 0.0
        else:
            bars_since_entry += 1
            tr_sum_since_entry += tr[i] if not np.isnan(tr[i]) else 0.0
            mean_tr_since_entry = tr_sum_since_entry / bars_since_entry

            exit_expansion_agotada = (
                bars_since_entry >= 2
                and not np.isnan(tr[i])
                and tr[i] < exp_exit * mean_tr_since_entry
            )
            exit_stop = close[i] < (entry_price - stop_atr * entry_atr)
            exit_hold_max = bars_since_entry >= hold_max

            if exit_expansion_agotada or exit_stop or exit_hold_max:
                exits[i] = True
                in_position = False
                entry_price = np.nan
                entry_atr = np.nan
                bars_since_entry = 0
                tr_sum_since_entry = 0.0

    entradas = pd.Series(entries, index=df.index)
    salidas = pd.Series(exits, index=df.index)
    return entradas, salidas