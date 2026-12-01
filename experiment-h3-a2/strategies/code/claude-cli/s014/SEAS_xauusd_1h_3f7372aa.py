import pandas as pd

PARAM_SPACE = {
    "horas_antes": (1, 8, "int"),              # horas antes del cierre semanal en que se evalúa la entrada
    "hora_cierre_viernes": (16, 23, "int"),     # hora aproximada (según el índice) del cierre semanal del viernes
    "lookback_semanas": (6, 20, "int"),         # nº de semanas previas cerradas usadas para la mediana de rango
    "umbral_multiplicador": (0.7, 1.5, "float"),# multiplicador sobre la mediana histórica de rango semanal
}


def _true_range(df):
    prev_close = df["close"].shift(1)  # solo pasado
    hl = df["high"] - df["low"]
    hc = (df["high"] - prev_close).abs()
    lc = (df["low"] - prev_close).abs()
    return pd.concat([hl, hc, lc], axis=1).max(axis=1)


def _week_key(df):
    # Clave semanal ISO (año*100+semana). Depende solo de la fecha de la propia
    # barra, nunca de barras futuras.
    iso = df.index.isocalendar()
    return iso["year"].astype(int) * 100 + iso["week"].astype(int)


def indicators(df, horas_antes, hora_cierre_viernes, lookback_semanas, umbral_multiplicador):
    week_key = _week_key(df)
    tr = _true_range(df)

    # Rango verdadero medio de la semana EN CURSO, calculado de forma expansiva
    # dentro de cada semana: en la barra t solo usa TR de barras <= t de esa
    # misma semana (nunca las horas posteriores todavía no cerradas).
    atr_semana_actual = tr.groupby(week_key).transform(lambda s: s.expanding().mean())

    # ATR medio de cada semana YA CERRADA (una fila por semana), ordenado
    # cronológicamente.
    atr_semanal_por_semana = tr.groupby(week_key).mean().sort_index()

    # Mediana de las `lookback_semanas` semanas previas: rolling(...).shift(1)
    # garantiza que la semana actual jamás entra en su propio umbral, y que
    # solo se usan semanas estrictamente anteriores (ya cerradas por completo).
    mediana_prev = (
        atr_semanal_por_semana
        .rolling(lookback_semanas, min_periods=lookback_semanas)
        .median()
        .shift(1)
    )
    mediana_atr_previas = week_key.map(mediana_prev)

    # Retorno de la semana en curso desde el primer cierre disponible de esa
    # semana (proxy del "cierre del lunes"): "first" dentro de un grupo
    # ordenado cronológicamente es siempre <= la barra actual, nunca futuro.
    primer_close_semana = df["close"].groupby(week_key).transform("first")
    retorno_semana = df["close"] / primer_close_semana - 1.0

    out = pd.DataFrame(index=df.index)
    out["true_range"] = tr
    out["atr_semana_actual"] = atr_semana_actual
    out["mediana_atr_previas"] = mediana_atr_previas
    out["umbral_atr"] = mediana_atr_previas * umbral_multiplicador
    out["retorno_semana"] = retorno_semana
    out["weekday"] = df.index.weekday  # lunes=0 ... viernes=4 ... domingo=6
    out["hour"] = df.index.hour
    return out


def generate_signals(df, horas_antes, hora_cierre_viernes, lookback_semanas, umbral_multiplicador):
    ind = indicators(df, horas_antes, hora_cierre_viernes, lookback_semanas, umbral_multiplicador)

    hora_entrada = hora_cierre_viernes - horas_antes

    cond_momento = (ind["weekday"] == 4) & (ind["hour"] == hora_entrada)
    cond_retorno_positivo = ind["retorno_semana"] > 0
    cond_rango_amplio = ind["atr_semana_actual"] > ind["umbral_atr"]

    entries = (cond_momento & cond_retorno_positivo & cond_rango_amplio).fillna(False).astype(bool)

    # Salida: última(s) barra(s) del viernes a partir de la hora de cierre
    # semanal aproximada, sin mantener exposición al fin de semana.
    exits = ((ind["weekday"] == 4) & (ind["hour"] >= hora_cierre_viernes)).fillna(False).astype(bool)

    return entries, exits