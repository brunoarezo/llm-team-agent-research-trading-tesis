import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_ini": (12, 17, "int"),
    "ventana_horas": (1, 4, "int"),
    "n_caida": (2, 8, "int"),
    "n_vol": (10, 60, "int"),
    "n_trend": (20, 100, "int"),
    "k_sigma": (1.0, 3.5, "float"),
    "k_tp": (0.5, 3.0, "float"),
    "hold_bars": (6, 30, "int"),
}


def indicators(df, hora_ini, ventana_horas, n_caida, n_vol, n_trend, k_sigma, k_tp, hold_bars):
    close = df["close"]

    ret_1h = close.pct_change()
    vol_n = ret_1h.rolling(n_vol).std()

    caida_acum = close.pct_change(n_caida)
    caida_score = caida_acum / vol_n

    sma_trend = close.rolling(n_trend).mean()

    hora = df.index.hour
    ventana_ini = hora_ini % 24
    horas_ventana = [(ventana_ini + h) % 24 for h in range(ventana_horas)]
    en_ventana_fixing = pd.Series(hora, index=df.index).isin(horas_ventana)

    min_caida_prev = close.shift(1).rolling(n_caida).min()

    out = pd.DataFrame(index=df.index)
    out["ret_1h"] = ret_1h
    out["vol_n"] = vol_n
    out["caida_acum"] = caida_acum
    out["caida_score"] = caida_score
    out["sma_trend"] = sma_trend
    out["en_ventana_fixing"] = en_ventana_fixing.astype(float)
    out["min_caida_prev"] = min_caida_prev

    return out


def generate_signals(df, hora_ini, ventana_horas, n_caida, n_vol, n_trend, k_sigma, k_tp, hold_bars):
    close = df["close"]
    ind = indicators(df, hora_ini, ventana_horas, n_caida, n_vol, n_trend, k_sigma, k_tp, hold_bars)

    en_ventana = ind["en_ventana_fixing"] > 0.5
    caida_anomala = ind["caida_score"] < -k_sigma
    en_tendencia_alcista = close > ind["sma_trend"]

    entries = en_ventana & caida_anomala & en_tendencia_alcista
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    close_vals = close.values
    vol_vals = ind["vol_n"].values
    stop_vals = ind["min_caida_prev"].values
    entry_idx = np.flatnonzero(entries.values)

    for i in entry_idx:
        entry_price = close_vals[i]
        vol_at_entry = vol_vals[i]
        stop_level = stop_vals[i]

        if np.isnan(vol_at_entry) or np.isnan(stop_level):
            continue

        tp_level = entry_price * (1.0 + k_tp * vol_at_entry)

        limite = min(i + hold_bars, n - 1)
        salida_idx = limite

        for j in range(i + 1, limite + 1):
            precio_j = close_vals[j]
            if precio_j >= tp_level or precio_j <= stop_level:
                salida_idx = j
                break

        exits.iloc[salida_idx] = True

    return entries, exits