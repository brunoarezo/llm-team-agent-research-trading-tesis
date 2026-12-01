import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.5, "float"),
    "hold_max": (5, 40, "int"),
}


def _spread_stats(df_a, df_b, ventana):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    spread = log_a - log_b
    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std()
    z = (spread - media) / desv
    return spread, media, desv, z


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max):
    spread, media, desv, z = _spread_stats(df_a, df_b, ventana)

    idx = df_a.index
    fecha = pd.Series(idx.date, index=idx)
    fecha_prev = fecha.shift(1)  # solo pasado
    primera_barra_sesion = fecha_prev.isna() | (fecha != fecha_prev)

    dia_semana = pd.Series(idx.dayofweek, index=idx)
    hora = pd.Series(idx.hour, index=idx)
    # Umbral de hora fijo (dominio: última barra horaria de la sesión regular
    # de EE.UU. arranca a las 15:00, sesión cierra a las 16:00). Se basa
    # únicamente en la marca de tiempo de la barra actual, no en barras futuras.
    cierre_forzado_viernes = (dia_semana == 4) & (hora >= 15)

    out = pd.DataFrame(index=idx)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["primera_barra_sesion"] = primera_barra_sesion
    out["cierre_forzado_viernes"] = cierre_forzado_viernes
    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max)
    z = ind["z"]
    primera_barra_sesion = ind["primera_barra_sesion"]
    cierre_forzado_viernes = ind["cierre_forzado_viernes"]

    idx = df_a.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()
    primera_vals = primera_barra_sesion.to_numpy()
    forzado_vals = cierre_forzado_viernes.to_numpy()

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    for i in range(n):
        zv = z_vals[i]
        valido = not np.isnan(zv)

        if posicion == 0:
            if valido and not primera_vals[i]:
                if zv <= -umbral_entrada:
                    entradas_largo.iloc[i] = True
                    posicion = 1
                    barras_en_posicion = 0
                elif zv >= umbral_entrada:
                    entradas_corto.iloc[i] = True
                    posicion = -1
                    barras_en_posicion = 0
        else:
            barras_en_posicion += 1
            salir = False
            if valido and abs(zv) <= umbral_salida:
                salir = True
            if barras_en_posicion >= hold_max:
                salir = True
            if forzado_vals[i]:
                salir = True

            if salir:
                if posicion == 1:
                    salidas_largo.iloc[i] = True
                else:
                    salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto