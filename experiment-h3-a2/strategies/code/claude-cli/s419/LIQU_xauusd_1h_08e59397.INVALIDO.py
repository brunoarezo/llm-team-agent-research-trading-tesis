import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_ini": (18, 3, "int"),
    "ancho_ventana": (2, 4, "int"),
    "pct_tics": (20, 40, "int"),
    "k_sigma": (1.0, 2.0, "float"),
    "hold_max": (3, 8, "int"),
}


def _horas_en_ventana(index, hora_ini, ancho_ventana):
    horas = index.hour
    offsets = np.arange(ancho_ventana) % 24
    ventana_horas = [(hora_ini + o) % 24 for o in offsets]
    return pd.Series(horas, index=index).isin(ventana_horas)


def indicators(df, hora_ini, ancho_ventana, pct_tics, k_sigma, hold_max):
    close = df["close"]
    volume = df["volume"]

    ret = close.pct_change()

    vol_pct_rank = volume.rolling(500, min_periods=50).apply(
        lambda x: (x.rank(pct=True).iloc[-1]) * 100.0, raw=False
    )

    ret_std = ret.rolling(100, min_periods=20).std()

    en_ventana = _horas_en_ventana(df.index, hora_ini, ancho_ventana).astype(float)

    out = pd.DataFrame(index=df.index)
    out["ret"] = ret
    out["vol_pct_rank"] = vol_pct_rank
    out["ret_std"] = ret_std
    out["en_ventana"] = en_ventana
    out["ret_zscore"] = ret / ret_std.replace(0, np.nan)
    return out


def generate_signals(df, hora_ini, ancho_ventana, pct_tics, k_sigma, hold_max):
    ind = indicators(df, hora_ini, ancho_ventana, pct_tics, k_sigma, hold_max)

    en_ventana = ind["en_ventana"] > 0.5
    baja_actividad = ind["vol_pct_rank"] <= pct_tics
    retorno_negativo_fuerte = (ind["ret"] < 0) & (ind["ret"].abs() > (k_sigma * ind["ret_std"]))

    entries = en_ventana & baja_actividad & retorno_negativo_fuerte
    entries = entries.fillna(False)

    hora_salida_londres = (hora_ini + ancho_ventana) % 24

    horas = df.index.hour
    es_hora_salida = pd.Series(horas == hora_salida_londres, index=df.index)

    exits = pd.Series(False, index=df.index)

    in_position = False
    barras_en_posicion = 0
    entries_arr = entries.values
    salida_hora_arr = es_hora_salida.values
    exits_arr = np.zeros(len(df), dtype=bool)

    for i in range(len(df)):
        if in_position:
            barras_en_posicion += 1
            if salida_hora_arr[i] or barras_en_posicion >= hold_max:
                exits_arr[i] = True
                in_position = False
                barras_en_posicion = 0

        if not in_position and entries_arr[i]:
            in_position = True
            barras_en_posicion = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits