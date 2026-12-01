import pandas as pd
import numpy as np

PARAM_SPACE = {
    "dia_entrada": (0, 4, "int"),
    "n_tendencia": (10, 60, "int"),
    "hold_bars": (3, 30, "int"),
}


def _semana_previa_info(df):
    """Calcula, para cada barra, el código de semana (ISO) y el retorno
    de la semana previa completa (cierre del viernes anterior frente al
    cierre del viernes previo a ese), usando solo datos ya materializados."""
    iso = df.index.isocalendar()
    week_id = iso["year"].astype(str) + "-" + iso["week"].astype(str)

    # Código entero creciente por orden de aparición (coincide con el orden
    # cronológico porque el índice del dataframe está ordenado en el tiempo).
    week_code, _ = pd.factorize(week_id.values, sort=False)

    close = df["close"].values
    tmp = pd.DataFrame({"close": close, "week_code": week_code}, index=df.index)

    # Último cierre de cada semana (para semanas ya elapsed esto es fijo).
    ultimo_cierre_semana = tmp.groupby("week_code")["close"].last()

    cierre_semana_anterior = ultimo_cierre_semana.shift(1)
    cierre_dos_semanas_atras = ultimo_cierre_semana.shift(2)
    retorno_semana_previa_por_codigo = (
        cierre_semana_anterior - cierre_dos_semanas_atras
    ) / cierre_dos_semanas_atras

    codigo_por_barra = pd.Series(week_code, index=df.index)
    retorno_semana_previa = codigo_por_barra.map(retorno_semana_previa_por_codigo)

    return week_code, retorno_semana_previa


def indicators(df, dia_entrada, n_tendencia, hold_bars):
    close = df["close"]

    sma_tendencia = close.rolling(window=n_tendencia, min_periods=n_tendencia).mean()
    dia_semana = pd.Series(df.index.dayofweek, index=df.index)
    week_code, retorno_semana_previa = _semana_previa_info(df)

    out = pd.DataFrame(
        {
            "sma_tendencia": sma_tendencia,
            "dia_semana": dia_semana,
            "semana_codigo": pd.Series(week_code, index=df.index),
            "retorno_semana_previa": retorno_semana_previa,
        },
        index=df.index,
    )
    return out


def generate_signals(df, dia_entrada, n_tendencia, hold_bars):
    ind = indicators(df, dia_entrada, n_tendencia, hold_bars)

    sma = ind["sma_tendencia"].values
    retorno_semana_previa = ind["retorno_semana_previa"].values
    dia_semana = ind["dia_semana"].values
    close = df["close"].values

    cond_dia = dia_semana == dia_entrada
    cond_tendencia = close > sma
    cond_semana_debil = retorno_semana_previa < 0.0
    cond_entrada_bruta = cond_dia & cond_tendencia & cond_semana_debil

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    en_posicion = False
    barras_en_trade = 0

    for i in range(n):
        if not en_posicion:
            if cond_entrada_bruta[i] and not np.isnan(sma[i]):
                entries[i] = True
                en_posicion = True
                barras_en_trade = 0
        else:
            barras_en_trade += 1
            salida_por_tiempo = barras_en_trade >= hold_bars
            salida_por_tendencia = (not np.isnan(sma[i])) and (close[i] < sma[i])
            if salida_por_tiempo or salida_por_tendencia:
                exits[i] = True
                en_posicion = False
                barras_en_trade = 0

    return pd.Series(entries, index=df.index), pd.Series(exits, index=df.index)