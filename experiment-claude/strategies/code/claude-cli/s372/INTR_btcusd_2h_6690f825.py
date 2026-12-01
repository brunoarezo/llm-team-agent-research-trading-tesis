import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_barras_caida": (3, 15, "int"),
    "pct_caida": (5.0, 40.0, "float"),
    "hold_max": (6, 40, "int"),
    "ventana_pct": (100, 400, "int"),
}


def _dias_entrada(df):
    # Viernes=4, Sabado=5, Domingo=6 en weekday() de pandas (UTC)
    return df.index.weekday.isin([4, 5, 6])


def indicators(df, n_barras_caida, pct_caida, hold_max, ventana_pct):
    close = df["close"]

    ret_acum = close.pct_change(n_barras_caida)

    umbral_pct = ret_acum.rolling(ventana_pct, min_periods=n_barras_caida + 1).quantile(
        pct_caida / 100.0
    )

    weekday = pd.Series(df.index.weekday, index=df.index)
    es_dia_entrada = pd.Series(_dias_entrada(df), index=df.index)

    out = pd.DataFrame(
        {
            "ret_acum": ret_acum,
            "umbral_pct": umbral_pct,
            "weekday": weekday,
            "es_dia_entrada": es_dia_entrada.astype(float),
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_barras_caida, pct_caida, hold_max, ventana_pct):
    ind = indicators(df, n_barras_caida, pct_caida, hold_max, ventana_pct)

    ret_acum = ind["ret_acum"]
    umbral_pct = ind["umbral_pct"]
    weekday = df.index.weekday

    es_dia_entrada = pd.Series(_dias_entrada(df), index=df.index)
    cae_fuerte = (ret_acum < 0) & (ret_acum < umbral_pct)

    entries_raw = es_dia_entrada & cae_fuerte
    entries_raw = entries_raw.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    en_posicion = False
    barras_en_posicion = 0

    es_lunes = pd.Series(weekday == 0, index=df.index)
    lunes_inicio = es_lunes & (~es_lunes.shift(1).fillna(False))

    for i in range(n):
        if not en_posicion:
            if entries_raw.iloc[i]:
                entries.iloc[i] = True
                en_posicion = True
                barras_en_posicion = 0
        else:
            barras_en_posicion += 1
            salir_por_lunes = bool(lunes_inicio.iloc[i])
            salir_por_hold = barras_en_posicion >= hold_max
            if salir_por_lunes or salir_por_hold:
                exits.iloc[i] = True
                en_posicion = False
                barras_en_posicion = 0

    return entries, exits