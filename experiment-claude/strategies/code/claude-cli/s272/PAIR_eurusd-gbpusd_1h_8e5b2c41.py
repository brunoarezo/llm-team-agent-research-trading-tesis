import pandas as pd
import numpy as np

PARAM_SPACE = {
    "push": (0.5, 3.0, "float"),
    "atr_n": (10, 60, "int"),
    "anchor_hour": (4, 7, "int"),
    "exit_hour": (14, 18, "int"),
}


def _residual(df_a, df_b):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    r = (log_a - log_b).reindex(df_a.index.union(df_b.index)).sort_index()
    r = r.reindex(df_a.index)
    return r


def indicators(df_a, df_b, push, atr_n, anchor_hour, exit_hour):
    idx = df_a.index
    r = _residual(df_a, df_b)

    hours = pd.Series(idx.hour, index=idx)
    dates = pd.Series(idx.date, index=idx)

    # ATR del residuo: media móvil de |cambio de barra a barra|, sin datos futuros
    atr_res = r.diff().abs().rolling(window=atr_n, min_periods=atr_n).mean()

    # Ancla asiática: último valor de r en la barra de anchor_hour de cada día,
    # propagada hacia adelante (ffill) hasta el día siguiente -> nunca usa el futuro
    is_anchor_bar = hours == anchor_hour
    anchor_val = r.where(is_anchor_bar)
    anchor = anchor_val.ffill()

    # Desplazamiento normalizado
    d = r - anchor
    n = d / atr_res.replace(0.0, np.nan)

    window_start = anchor_hour + 1  # primera hora de la ventana de apertura
    window_end = exit_hour - 1      # última hora en la que se puede detectar la señal
    if window_end < window_start:
        window_end = window_start

    in_entry_window = (hours >= window_start) & (hours <= window_end)
    in_holding_window = (hours > anchor_hour) & (hours <= exit_hour)

    out = pd.DataFrame(index=idx)
    out["r"] = r
    out["atr_res"] = atr_res
    out["anchor"] = anchor
    out["d"] = d
    out["n"] = n
    out["in_entry_window"] = in_entry_window
    out["in_holding_window"] = in_holding_window
    out["date"] = dates.values
    out["is_exit_bar"] = hours == exit_hour
    return out


def generate_signals(df_a, df_b, push, atr_n, anchor_hour, exit_hour):
    ind = indicators(df_a, df_b, push, atr_n, anchor_hour, exit_hour)
    idx = ind.index
    n = ind["n"]
    date = ind["date"]

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    half = push / 2.0

    pos = 0  # 0 sin posicion, 1 largo spread, -1 corto spread
    traded_today = None  # fecha del ultimo dia en que ya se entro

    for i in range(len(idx)):
        n_i = n.iloc[i]
        in_entry = bool(ind["in_entry_window"].iloc[i])
        in_holding = bool(ind["in_holding_window"].iloc[i])
        is_exit_bar = bool(ind["is_exit_bar"].iloc[i])
        today = date.iloc[i]

        if pos == 0:
            if traded_today is not None and traded_today != today:
                traded_today = None

            if in_entry and traded_today != today and not pd.isna(n_i):
                if n_i < -push:
                    entradas_largo.iloc[i] = True
                    pos = 1
                    traded_today = today
                elif n_i > push:
                    entradas_corto.iloc[i] = True
                    pos = -1
                    traded_today = today
        else:
            force_exit = is_exit_bar or not in_holding
            early_exit = False
            if not pd.isna(n_i):
                if pos == 1 and n_i >= -half:
                    early_exit = True
                elif pos == -1 and n_i <= half:
                    early_exit = True

            if force_exit or early_exit:
                if pos == 1:
                    salidas_largo.iloc[i] = True
                else:
                    salidas_corto.iloc[i] = True
                pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto