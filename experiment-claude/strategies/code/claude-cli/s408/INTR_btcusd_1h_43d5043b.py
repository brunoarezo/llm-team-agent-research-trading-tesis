import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ancho_franja": (2, 8, "int"),
    "franja_previa": (3, 16, "int"),
    "umbral_debilidad": (0.2, 2.0, "float"),
}


def _session_bars(df, ancho_franja):
    # Barras desde la apertura europea (06:00 UTC) dentro de cada franja de ancho_franja
    hora = df.index.hour
    inicio_franja = (hora - 6) % 24
    en_franja = inicio_franja < ancho_franja
    pos_en_franja = inicio_franja.where(en_franja, other=-1)
    es_primera_barra = en_franja & (inicio_franja == 0)
    return en_franja, pos_en_franja, es_primera_barra


def indicators(df, ancho_franja, franja_previa, umbral_debilidad):
    close = df["close"]
    ret = close.pct_change()

    # desviacion tipica rodante de retornos horarios (240 barras), desplazada 1
    # para no usar la barra actual en su propio calculo
    vol_rodante = ret.rolling(240).std().shift(1)

    # retorno acumulado de las franja_previa barras ya cerradas, antes de la barra actual
    ret_acumulado_previo = (close.shift(1) / close.shift(1 + franja_previa) - 1.0)

    umbral_nivel = -umbral_debilidad * vol_rodante

    en_franja, pos_en_franja, es_primera_barra = _session_bars(df, ancho_franja)

    out = pd.DataFrame(index=df.index)
    out["retorno_horario"] = ret
    out["vol_rodante_240"] = vol_rodante
    out["ret_acumulado_previo"] = ret_acumulado_previo
    out["umbral_nivel"] = umbral_nivel
    out["pos_en_franja"] = pos_en_franja
    out["es_primera_barra_franja"] = es_primera_barra.astype(int)
    out["debilidad_previa"] = (ret_acumulado_previo < umbral_nivel).astype(int)

    return out


def generate_signals(df, ancho_franja, franja_previa, umbral_debilidad):
    ind = indicators(df, ancho_franja, franja_previa, umbral_debilidad)

    es_primera_barra = ind["es_primera_barra_franja"] == 1
    debilidad_previa = ind["debilidad_previa"] == 1
    datos_validos = ind["vol_rodante_240"].notna() & ind["ret_acumulado_previo"].notna()

    entries = (es_primera_barra & debilidad_previa & datos_validos).fillna(False)

    # salida: ancho_franja barras despues de la entrada (fin de la franja de relevo)
    entry_idx = np.flatnonzero(entries.to_numpy())
    exits = pd.Series(False, index=df.index)
    n = len(df)
    exit_positions = entry_idx + ancho_franja
    exit_positions = exit_positions[exit_positions < n]
    exits.iloc[exit_positions] = True

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits