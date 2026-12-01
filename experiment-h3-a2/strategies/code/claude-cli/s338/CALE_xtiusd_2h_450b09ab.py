import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (0, 22, "int"),
    "hora_salida": (0, 22, "int"),
    "n_ret": (2, 15, "int"),
    "umbral_ret": (-4.0, 2.0, "float"),
    "max_barras_espera": (6, 20, "int"),
}


def indicators(df, hora_entrada, hora_salida, n_ret, umbral_ret, max_barras_espera):
    close = df["close"]

    cumret = close.pct_change(n_ret) * 100.0

    hora = df.index.hour.to_series(index=df.index)
    dow = df.index.dayofweek.to_series(index=df.index)

    out = pd.DataFrame(index=df.index)
    out["cumret"] = cumret
    out["hora"] = hora
    out["dow"] = dow
    return out


def generate_signals(df, hora_entrada, hora_salida, n_ret, umbral_ret, max_barras_espera):
    close = df["close"]

    hora_entrada_norm = int((hora_entrada // 2) * 2)
    hora_salida_norm = int((hora_salida // 2) * 2)

    hora = pd.Series(df.index.hour, index=df.index)
    dow = pd.Series(df.index.dayofweek, index=df.index)

    cumret = close.pct_change(n_ret) * 100.0

    es_martes_entrada = (dow == 1) & (hora == hora_entrada_norm)
    cobertura_presiono = cumret < umbral_ret

    entries = (es_martes_entrada & cobertura_presiono).fillna(False)

    es_miercoles_salida = (dow == 2) & (hora == hora_salida_norm)

    grupos = entries.cumsum()
    barras_desde_entrada = df.groupby(grupos).cumcount()
    salida_por_tiempo = (grupos > 0) & (barras_desde_entrada == max_barras_espera)

    exits = (es_miercoles_salida | salida_por_tiempo).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits