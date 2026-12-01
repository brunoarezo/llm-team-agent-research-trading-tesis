import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_inicio": (0, 10, "int"),
    "ancho_ventana": (2, 8, "int"),
    "n_caida": (2, 12, "int"),
    "umbral_caida": (0.5, 3.0, "float"),
    "hold_bars": (3, 24, "int"),
}


def indicators(df, hora_inicio, ancho_ventana, n_caida, umbral_caida, hold_bars):
    close = df["close"]
    volume = df["volume"]

    ret_1h = close.pct_change()
    vol_std_100 = ret_1h.rolling(100, min_periods=20).std()
    vol_mean_100 = volume.rolling(100, min_periods=20).mean()

    ret_acum_caida = close.pct_change(n_caida)

    hour = df.index.hour
    hora_fin = (hora_inicio + ancho_ventana) % 24
    if hora_inicio < hora_fin:
        en_ventana = (hour >= hora_inicio) & (hour < hora_fin)
    else:
        en_ventana = (hour >= hora_inicio) | (hour < hora_fin)
    en_ventana = pd.Series(en_ventana, index=df.index)

    umbral_retorno = -umbral_caida * vol_std_100

    close_previo_caida = close.shift(n_caida)

    out = pd.DataFrame(index=df.index)
    out["ret_1h"] = ret_1h
    out["vol_std_100"] = vol_std_100
    out["vol_mean_100"] = vol_mean_100
    out["ret_acum_caida"] = ret_acum_caida
    out["umbral_retorno"] = umbral_retorno
    out["en_ventana"] = en_ventana
    out["close_previo_caida"] = close_previo_caida
    out["volumen_bajo"] = volume < vol_mean_100

    return out


def generate_signals(df, hora_inicio, ancho_ventana, n_caida, umbral_caida, hold_bars):
    ind = indicators(df, hora_inicio, ancho_ventana, n_caida, umbral_caida, hold_bars)

    cond_ventana = ind["en_ventana"].fillna(False)
    cond_caida = (ind["ret_acum_caida"] < ind["umbral_retorno"]).fillna(False)
    cond_vol_bajo = ind["volumen_bajo"].fillna(False)

    senal = cond_ventana & cond_caida & cond_vol_bajo

    entries = senal.shift(1).fillna(False).astype(bool)

    exits = pd.Series(False, index=df.index)
    close = df["close"]

    in_position = False
    entry_idx = -1
    close_objetivo = np.nan

    entries_arr = entries.to_numpy()
    close_arr = close.to_numpy()
    close_previo_caida_arr = ind["close_previo_caida"].to_numpy()
    exits_arr = np.zeros(len(df), dtype=bool)

    for i in range(len(df)):
        if not in_position and entries_arr[i]:
            in_position = True
            entry_idx = i
            close_objetivo = close_previo_caida_arr[i]
            continue

        if in_position:
            barras_desde_entrada = i - entry_idx
            recupero = (
                not np.isnan(close_objetivo) and close_arr[i] >= close_objetivo
            )
            if barras_desde_entrada >= hold_bars or recupero:
                exits_arr[i] = True
                in_position = False
                entry_idx = -1
                close_objetivo = np.nan

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits