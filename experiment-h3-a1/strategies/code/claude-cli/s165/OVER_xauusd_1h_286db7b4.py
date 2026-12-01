import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (17, 23, "int"),
    "hora_salida": (0, 6, "int"),
    "n_actividad": (5, 30, "int"),
    "max_barras": (20, 60, "int"),
    "pct_extremo": (0.05, 0.25, "float"),
}


def indicators(df, hora_entrada, hora_salida, n_actividad, max_barras, pct_extremo):
    hour = pd.Series(df.index.hour, index=df.index)

    # Volumen de tics acumulado en las ultimas n_actividad barras (barras ya cerradas).
    vol_acum = df["volume"].rolling(n_actividad, min_periods=n_actividad).sum()

    # Mediana de ese volumen acumulado en las ultimas 20 sesiones a la misma hora,
    # excluyendo el valor de la sesion actual (shift(1) dentro de cada grupo horario).
    mediana_hora = vol_acum.groupby(hour).transform(
        lambda s: s.shift(1).rolling(20, min_periods=10).median()
    )

    rolling_high = df["high"].rolling(n_actividad, min_periods=n_actividad).max()
    rolling_low = df["low"].rolling(n_actividad, min_periods=n_actividad).min()
    rango = rolling_high - rolling_low
    umbral_superior = rolling_low + (1.0 - pct_extremo) * rango

    out = pd.DataFrame(index=df.index)
    out["hour"] = hour
    out["vol_acum"] = vol_acum
    out["mediana_hora"] = mediana_hora
    out["rolling_high"] = rolling_high
    out["rolling_low"] = rolling_low
    out["rango"] = rango
    out["umbral_superior"] = umbral_superior
    return out


def generate_signals(df, hora_entrada, hora_salida, n_actividad, max_barras, pct_extremo):
    ind = indicators(df, hora_entrada, hora_salida, n_actividad, max_barras, pct_extremo)

    es_hora_entrada = ind["hour"] == hora_entrada
    es_hora_salida = ind["hour"] == hora_salida

    actividad_confirmada = ind["vol_acum"] > ind["mediana_hora"]
    no_extremo = df["close"] <= ind["umbral_superior"]

    entries = (
        es_hora_entrada
        & actividad_confirmada
        & no_extremo
        & ind["vol_acum"].notna()
        & ind["mediana_hora"].notna()
    ).fillna(False)

    n = len(df)
    posiciones = np.arange(n)
    idx_entrada = pd.Series(
        np.where(entries.values, posiciones, np.nan), index=df.index
    )
    ultima_entrada = idx_entrada.ffill()
    barras_transcurridas = posiciones - ultima_entrada.values
    salida_forzada = pd.Series(barras_transcurridas >= max_barras, index=df.index)
    salida_forzada = salida_forzada & ultima_entrada.notna()

    exits = (es_hora_salida | salida_forzada).fillna(False)

    return entries, exits