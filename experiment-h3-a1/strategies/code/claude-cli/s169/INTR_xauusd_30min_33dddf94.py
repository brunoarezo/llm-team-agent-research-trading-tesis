import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (8, 18, "int"),      # hora del día (en el huso horario del índice) que marca el inicio
                                          # de la barra de 30min de entrada -> ventana de apertura de contado NY
    "factor_actividad": (1.0, 3.0, "float"),  # múltiplo de la media histórica de tics para considerar "actividad alta"
    "n_dias": (10, 60, "int"),           # nº de ocurrencias pasadas de la misma franja horaria usadas en la media
    "hold_bars": (2, 10, "int"),         # barras de 30min que se mantiene la posición (salida por tiempo)
}


def indicators(df, hora_entrada, factor_actividad, n_dias, hold_bars):
    """
    Devuelve los valores continuos usados para construir la señal, todos
    calculados exclusivamente con información de la barra anterior (t-1)
    o anteriores, nunca con la barra actual t.
    """
    idx = df.index
    hour = idx.hour
    minute = idx.minute

    volumen = df["volume"].astype(float)
    cuerpo = df["close"] - df["open"]

    # Franja horaria = combinación hora:minuto (cada slot de 30min del día).
    slot = hour * 100 + minute
    slot_series = pd.Series(slot, index=idx)

    # Media histórica del volumen de tics para cada franja horaria, usando
    # solo las n_dias ocurrencias PREVIAS de esa misma franja (shift(1)
    # dentro de cada grupo excluye la ocurrencia actual -> nada de futuro).
    min_periodos = max(5, n_dias // 3)

    def _media_pasada(s):
        return s.rolling(window=n_dias, min_periods=min_periodos).mean().shift(1)

    media_slot = volumen.groupby(slot_series).transform(_media_pasada)

    # Todo lo que entra en la decisión de la barra t se refiere a la barra
    # t-1 ya cerrada: desplazamos una posición hacia el futuro para que,
    # en la fila t, aparezcan los valores calculados en t-1.
    vol_tics_anterior = volumen.shift(1)
    vol_tics_media_franja = media_slot.shift(1)
    cuerpo_barra_anterior = cuerpo.shift(1)

    ratio_actividad = vol_tics_anterior / vol_tics_media_franja

    en_ventana_ny = pd.Series(
        (hour == hora_entrada) & (minute == 0), index=idx
    )

    out = pd.DataFrame(
        {
            "vol_tics_anterior": vol_tics_anterior,
            "vol_tics_media_franja": vol_tics_media_franja,
            "ratio_actividad": ratio_actividad,
            "cuerpo_barra_anterior": cuerpo_barra_anterior,
            "en_ventana_ny": en_ventana_ny.astype(float),
        },
        index=idx,
    )
    return out


def generate_signals(df, hora_entrada, factor_actividad, n_dias, hold_bars):
    ind = indicators(df, hora_entrada, factor_actividad, n_dias, hold_bars)

    actividad_alta = ind["ratio_actividad"] > factor_actividad
    flujo_comprado = ind["cuerpo_barra_anterior"] > 0
    ventana_valida = ind["en_ventana_ny"] > 0

    entradas_candidatas = (
        ventana_valida.fillna(False)
        & actividad_alta.fillna(False)
        & flujo_comprado.fillna(False)
    ).to_numpy()

    low = df["low"].to_numpy()
    close = df["close"].to_numpy()
    n = len(df)

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    en_posicion = False
    barra_entrada = -1
    minimo_entrada = np.nan

    for i in range(n):
        if en_posicion:
            barras_transcurridas = i - barra_entrada
            toco_stop = close[i] < minimo_entrada
            cumplio_plazo = barras_transcurridas >= hold_bars
            if toco_stop or cumplio_plazo:
                exits[i] = True
                en_posicion = False

        if (not en_posicion) and entradas_candidatas[i]:
            entries[i] = True
            en_posicion = True
            barra_entrada = i
            minimo_entrada = low[i]

    return (
        pd.Series(entries, index=df.index),
        pd.Series(exits, index=df.index),
    )