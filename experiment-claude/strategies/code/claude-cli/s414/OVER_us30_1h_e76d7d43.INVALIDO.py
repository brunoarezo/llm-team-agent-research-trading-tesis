import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vent_rango": (10, 60, "int"),
    "umbral_rango": (0.7, 1.15, "float"),
}


def _session_id(index):
    # Agrupa barras por día de sesión (asumiendo barras horarias de la sesión americana)
    return pd.Series(index.date, index=index)


def indicators(df, vent_rango, umbral_rango):
    sesion = _session_id(df.index)

    # Rango acumulado dentro del dia, usando solo barras ya cerradas (incluye la actual)
    high_acum = df.groupby(sesion)["high"].cummax()
    low_acum = df.groupby(sesion)["low"].cummin()
    rango_diurno_acum = high_acum - low_acum

    # Rango total del dia: el ultimo valor del rango acumulado de cada sesion
    rango_diario_final = rango_diurno_acum.groupby(sesion.values).transform("last")

    # Mediana historica del rango diario final, calculada por dia (sin repetirse por barra
    # dentro del mismo dia), y desplazada para no incluir el dia actual
    rango_por_dia = rango_diario_final.groupby(sesion.values).first()
    mediana_rango = rango_por_dia.rolling(vent_rango, min_periods=vent_rango).median().shift(1)
    mediana_rango_barra = sesion.map(mediana_rango)

    # Marca de ultima barra de la sesion (para la entrada) y primera barra (para la salida)
    es_ultima_barra = sesion != sesion.shift(-1)
    es_ultima_barra.iloc[-1] = True
    es_primera_barra = sesion != sesion.shift(1)

    out = pd.DataFrame(index=df.index)
    out["rango_diurno_acum"] = rango_diurno_acum
    out["mediana_rango_historica"] = mediana_rango_barra
    out["umbral_nivel"] = mediana_rango_barra * umbral_rango
    out["es_ultima_barra"] = es_ultima_barra.astype(float)
    out["es_primera_barra"] = es_primera_barra.astype(float)
    return out


def generate_signals(df, vent_rango, umbral_rango):
    ind = indicators(df, vent_rango, umbral_rango)

    es_ultima_barra = ind["es_ultima_barra"] > 0.5
    es_primera_barra = ind["es_primera_barra"] > 0.5

    rango_valido = ind["mediana_rango_historica"].notna()
    rango_estrecho = ind["rango_diurno_acum"] < ind["umbral_nivel"]

    entries = es_ultima_barra & rango_valido & rango_estrecho
    exits = es_primera_barra & ~entries

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits