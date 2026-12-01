import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (0, 4, "int"),
    "hora_salida": (7, 10, "int"),
    "umbral_actividad": (0.5, 0.9, "float"),
    "ventana_actividad": (48, 240, "int"),
    "lookback_dir": (1, 3, "int"),
}


def indicators(df, hora_entrada, hora_salida, umbral_actividad, ventana_actividad, lookback_dir):
    hora = df.index.hour

    vol_mediano = df["volume"].rolling(
        window=ventana_actividad, min_periods=max(5, ventana_actividad // 4)
    ).median().shift(1)

    vol_actual = df["volume"]
    ratio_actividad = vol_actual / vol_mediano

    close_prev = df["close"].shift(lookback_dir)
    direccion = df["close"] - close_prev

    en_ventana_entrada = (hora >= hora_entrada) & (hora <= hora_entrada + 1)
    en_ventana_salida = hora >= hora_salida

    out = pd.DataFrame(index=df.index)
    out["vol_mediano"] = vol_mediano
    out["ratio_actividad"] = ratio_actividad
    out["direccion"] = direccion
    out["en_ventana_entrada"] = en_ventana_entrada.astype(int)
    out["en_ventana_salida"] = en_ventana_salida.astype(int)
    return out


def generate_signals(df, hora_entrada, hora_salida, umbral_actividad, ventana_actividad, lookback_dir):
    ind = indicators(df, hora_entrada, hora_salida, umbral_actividad, ventana_actividad, lookback_dir)

    cond_ventana = ind["en_ventana_entrada"] == 1
    cond_actividad = ind["ratio_actividad"] < umbral_actividad
    cond_direccion = ind["direccion"] < 0

    raw_entries = (cond_ventana & cond_actividad & cond_direccion).fillna(False)
    raw_exits_hora = (ind["en_ventana_salida"] == 1).fillna(False)

    hold_max = 48

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    posicion_abierta = False
    barras_en_pos = 0

    raw_entries_arr = raw_entries.to_numpy()
    raw_exits_hora_arr = raw_exits_hora.to_numpy()

    entries_arr = np.zeros(len(df), dtype=bool)
    exits_arr = np.zeros(len(df), dtype=bool)

    for i in range(len(df)):
        if not posicion_abierta:
            if raw_entries_arr[i]:
                entries_arr[i] = True
                posicion_abierta = True
                barras_en_pos = 0
        else:
            barras_en_pos += 1
            if raw_exits_hora_arr[i] or barras_en_pos >= hold_max:
                exits_arr[i] = True
                posicion_abierta = False
                barras_en_pos = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits