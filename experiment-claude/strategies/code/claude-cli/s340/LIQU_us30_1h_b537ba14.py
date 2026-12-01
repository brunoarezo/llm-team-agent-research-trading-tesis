import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (17, 21, "int"),
    "umbral_ret": (0.001, 0.010, "float"),
    "hold_bars": (1, 8, "int"),
    "min_ret_dia": (0.0002, 0.005, "float"),
}


def _session_return(df, hora_entrada):
    """Retorno de la sesión hasta la barra de hora_entrada, medido desde el
    cierre de la primera barra completa del día."""
    fecha = df.index.normalize()
    hora = df.index.hour

    primer_cierre = (
        df["close"].groupby(fecha).transform("first")
    )
    # Solo válido a partir de que exista al menos una barra previa cerrada
    ret_sesion = df["close"] / primer_cierre - 1.0

    es_hora_entrada = hora == hora_entrada
    return ret_sesion, es_hora_entrada, fecha


def indicators(df, hora_entrada, umbral_ret, hold_bars, min_ret_dia):
    ret_sesion, es_hora_entrada, fecha = _session_return(df, hora_entrada)

    # Barras transcurridas desde la primera barra del día (para exigir
    # una sesión con recorrido mínimo antes de evaluar el umbral)
    barra_idx_dia = df.groupby(fecha).cumcount()

    out = pd.DataFrame(index=df.index)
    out["ret_sesion"] = ret_sesion
    out["es_hora_entrada"] = es_hora_entrada.astype(float)
    out["barra_idx_dia"] = barra_idx_dia.astype(float)
    return out


def generate_signals(df, hora_entrada, umbral_ret, hold_bars, min_ret_dia):
    ret_sesion, es_hora_entrada, fecha = _session_return(df, hora_entrada)
    barra_idx_dia = df.groupby(fecha).cumcount()

    sesion_debil = ret_sesion < -umbral_ret
    recorrido_minimo = ret_sesion.abs() >= min_ret_dia

    entries = es_hora_entrada & sesion_debil & recorrido_minimo
    entries = entries.fillna(False)

    # Salida: hold_bars barras después de cada entrada (posición shiftada
    # hacia adelante, usando solo información ya conocida en el momento
    # de programar la salida)
    exit_positions = np.zeros(len(df), dtype=bool)
    entry_idx = np.where(entries.to_numpy())[0]
    n = len(df)
    for i in entry_idx:
        j = i + hold_bars
        if j < n:
            exit_positions[j] = True

    exits = pd.Series(exit_positions, index=df.index)

    return entries, exits