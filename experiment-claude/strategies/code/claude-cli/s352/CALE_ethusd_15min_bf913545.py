import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_inicio": (0, 12, "int"),
    "duracion_horas": (4, 14, "int"),
    "n_barras_debilidad": (2, 12, "int"),
    "umbral_caida": (0.3, 3.0, "float"),
    "ventana_vol": (20, 150, "int"),
}


def indicators(df, hora_inicio, duracion_horas, n_barras_debilidad, umbral_caida, ventana_vol):
    close = df["close"]
    ret = close.pct_change()

    hora = df.index.hour.to_numpy()
    hora_fin = (hora_inicio + duracion_horas) % 24

    if hora_inicio <= hora_fin:
        en_ventana = (hora >= hora_inicio) & (hora < hora_fin)
    else:
        en_ventana = (hora >= hora_inicio) | (hora < hora_fin)
    en_ventana = pd.Series(en_ventana, index=df.index)

    ret_acum = ret.rolling(n_barras_debilidad).sum()
    stdev_vol = ret.shift(1).rolling(ventana_vol).std()
    umbral_dinamico = -umbral_caida * stdev_vol

    out = pd.DataFrame(index=df.index)
    out["ret"] = ret
    out["en_ventana_baja_liquidez"] = en_ventana.astype(float)
    out["ret_acumulado_debilidad"] = ret_acum
    out["stdev_vol_previa"] = stdev_vol
    out["umbral_dinamico"] = umbral_dinamico
    out["cierre_debil"] = (ret_acum < umbral_dinamico).astype(float)
    return out


def generate_signals(df, hora_inicio, duracion_horas, n_barras_debilidad, umbral_caida, ventana_vol):
    ind = indicators(df, hora_inicio, duracion_horas, n_barras_debilidad, umbral_caida, ventana_vol)

    close = df["close"]
    ret = ind["ret"]
    ret_acum = ret.rolling(n_barras_debilidad).sum()
    stdev_vol = ret.shift(1).rolling(ventana_vol).std()
    umbral_dinamico = -umbral_caida * stdev_vol

    hora = df.index.hour.to_numpy()
    hora_fin = (hora_inicio + duracion_horas) % 24
    if hora_inicio <= hora_fin:
        en_ventana = (hora >= hora_inicio) & (hora < hora_fin)
    else:
        en_ventana = (hora >= hora_inicio) | (hora < hora_fin)
    en_ventana = pd.Series(en_ventana, index=df.index)

    condicion_debilidad = (ret_acum < umbral_dinamico) & ret_acum.notna() & umbral_dinamico.notna()
    candidata = en_ventana & condicion_debilidad

    dia = pd.Series(df.index.date, index=df.index)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    n = len(df)
    hold_max = duracion_horas * 4  # en barras de 15min, tope de seguridad
    desplazamiento_salida = max(1, n_barras_debilidad)  # barras tras fin de ventana para reaparicion de liquidez

    hora_salida_objetivo = (hora_fin + (desplazamiento_salida * 15) // 60) % 24

    en_posicion = False
    dia_entrada_usado = None
    barra_entrada_idx = -1

    candidata_arr = candidata.to_numpy()
    dia_arr = dia.to_numpy()
    hora_arr = hora

    for i in range(n):
        if not en_posicion:
            if candidata_arr[i]:
                if dia_entrada_usado is None or dia_arr[i] != dia_entrada_usado:
                    entries.iloc[i] = True
                    en_posicion = True
                    dia_entrada_usado = dia_arr[i]
                    barra_entrada_idx = i
        else:
            barras_transcurridas = i - barra_entrada_idx
            if hora_arr[i] == hora_salida_objetivo or barras_transcurridas >= hold_max:
                exits.iloc[i] = True
                en_posicion = False

    if en_posicion:
        exits.iloc[n - 1] = True

    return entries, exits