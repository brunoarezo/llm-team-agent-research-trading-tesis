import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (10, 20, "int"),
    "hora_salida": (10, 20, "int"),
    "tolerancia_horas": (0, 2, "int"),
}


def _hora_cierre_valida(df, hora_objetivo, tolerancia_horas):
    """
    Para cada barra, determina si es la última barra disponible de ese día
    cuya hora está dentro de [hora_objetivo - tolerancia, hora_objetivo],
    usando solo información pasada/presente (no se mira hacia adelante).
    """
    idx = df.index
    horas = idx.hour
    dias = idx.normalize()

    dentro_ventana = (horas <= hora_objetivo) & (horas >= hora_objetivo - tolerancia_horas)

    df_tmp = pd.DataFrame({"dia": dias, "hora": horas, "dentro": dentro_ventana}, index=idx)

    # Hora máxima acumulada dentro de la ventana, por día, usando solo datos
    # ya vistos (expanding), para no usar el máximo futuro del día.
    hora_valida = df_tmp["hora"].where(df_tmp["dentro"])
    max_hora_acum = hora_valida.groupby(df_tmp["dia"]).cummax()

    # Una barra se considera "cierre del día" si su hora coincide con el
    # máximo acumulado hasta ese momento dentro de la ventana permitida.
    es_candidata = df_tmp["dentro"] & (df_tmp["hora"] == max_hora_acum)

    return es_candidata


def indicators(df, hora_entrada, hora_salida, tolerancia_horas):
    idx = df.index
    dow = idx.dayofweek  # lunes=0 ... jueves=3, viernes=4

    es_jueves = pd.Series(dow == 3, index=idx)
    es_viernes = pd.Series(dow == 4, index=idx)

    candidata_entrada = _hora_cierre_valida(df, hora_entrada, tolerancia_horas)
    candidata_salida = _hora_cierre_valida(df, hora_salida, tolerancia_horas)

    out = pd.DataFrame(index=idx)
    out["dow"] = dow.astype(float)
    out["es_jueves"] = es_jueves.astype(float)
    out["es_viernes"] = es_viernes.astype(float)
    out["candidata_cierre_entrada"] = candidata_entrada.astype(float)
    out["candidata_cierre_salida"] = candidata_salida.astype(float)

    return out


def generate_signals(df, hora_entrada, hora_salida, tolerancia_horas):
    ind = indicators(df, hora_entrada, hora_salida, tolerancia_horas)

    entradas = (ind["es_jueves"] == 1.0) & (ind["candidata_cierre_entrada"] == 1.0)
    salidas = (ind["es_viernes"] == 1.0) & (ind["candidata_cierre_salida"] == 1.0)

    entradas = entradas.fillna(False).astype(bool)
    salidas = salidas.fillna(False).astype(bool)

    return entradas, salidas