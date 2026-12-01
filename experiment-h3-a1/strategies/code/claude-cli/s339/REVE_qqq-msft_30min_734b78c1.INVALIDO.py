import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (65, 130, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.1, 1.0, "float"),
    "z_stop": (2.5, 5.0, "float"),
}


def _spread_stats(df_a, df_b, ventana):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx, "close"]
    close_b = df_b.loc[idx, "close"]

    spread = np.log(close_a) - np.log(close_b)
    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std()
    z = (spread - media) / desv

    fecha = pd.Series(idx.date, index=idx)
    barra_del_dia = fecha.groupby(fecha).cumcount()
    tam_dia = fecha.map(fecha.value_counts())
    primera_barra = barra_del_dia == 0
    ultima_barra = barra_del_dia == (tam_dia - 1)

    return idx, spread, media, desv, z, primera_barra, ultima_barra


def indicators(df_a, df_b, ventana, z_entrada, z_salida, z_stop):
    idx, spread, media, desv, z, primera_barra, ultima_barra = _spread_stats(
        df_a, df_b, ventana
    )

    out = pd.DataFrame(index=idx)
    out["spread"] = spread
    out["media_movil"] = media
    out["desv_movil"] = desv
    out["z"] = z
    out["primera_barra_sesion"] = primera_barra
    out["ultima_barra_sesion"] = ultima_barra
    return out


def generate_signals(df_a, df_b, ventana, z_entrada, z_salida, z_stop):
    idx, spread, media, desv, z, primera_barra, ultima_barra = _spread_stats(
        df_a, df_b, ventana
    )

    z = z.fillna(0.0)
    valido = desv.notna() & desv.gt(0) & media.notna()
    permitido = valido & (~primera_barra) & (~ultima_barra)

    entradas_largo = permitido & (z < -z_entrada)
    entradas_corto = permitido & (z > z_entrada)

    salidas_largo = valido & ((z.abs() < z_salida) | (z < -z_stop))
    salidas_corto = valido & ((z.abs() < z_salida) | (z > z_stop))

    # Forzar salida en la última barra de la sesión (de entrada o siguiente),
    # como red de seguridad adicional al criterio de reversión/stop.
    salidas_largo = salidas_largo | ultima_barra
    salidas_corto = salidas_corto | ultima_barra

    # Exclusividad estricta entre las cuatro series.
    entradas_largo = entradas_largo & ~entradas_corto
    entradas_corto = entradas_corto & ~entradas_largo

    salidas_largo = salidas_largo & ~entradas_largo
    salidas_corto = salidas_corto & ~entradas_corto

    entradas_largo = entradas_largo.reindex(idx, fill_value=False)
    salidas_largo = salidas_largo.reindex(idx, fill_value=False)
    entradas_corto = entradas_corto.reindex(idx, fill_value=False)
    salidas_corto = salidas_corto.reindex(idx, fill_value=False)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto