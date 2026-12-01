import pandas as pd

PARAM_SPACE = {
    "hora_entrada": (10, 22, "int"),
    "hora_salida": (2, 14, "int"),
    "umbral_caida": (0.3, 4.0, "float"),
    "hold_max": (12, 48, "int"),
}


def indicators(df, hora_entrada, hora_salida, umbral_caida, hold_max):
    dia = df.index.floor("D")
    open_dia = df.groupby(dia)["open"].transform("first")
    retorno_sesion_pct = (df["close"] - open_dia) / open_dia * 100.0

    hora = pd.Series(df.index.hour, index=df.index)
    es_hora_entrada = (hora == hora_entrada).astype(int)
    es_hora_salida = (hora == hora_salida).astype(int)
    filtro_caida_ok = (retorno_sesion_pct >= -umbral_caida).astype(int)

    entradas_validas = ((hora == hora_entrada) & (retorno_sesion_pct >= -umbral_caida))
    trade_id = entradas_validas.cumsum()
    barras_desde_entrada = df.groupby(trade_id).cumcount()

    return pd.DataFrame(
        {
            "open_dia": open_dia,
            "retorno_sesion_pct": retorno_sesion_pct,
            "hora": hora,
            "es_hora_entrada": es_hora_entrada,
            "es_hora_salida": es_hora_salida,
            "filtro_caida_ok": filtro_caida_ok,
            "barras_desde_entrada": barras_desde_entrada,
        },
        index=df.index,
    )


def generate_signals(df, hora_entrada, hora_salida, umbral_caida, hold_max):
    dia = df.index.floor("D")
    open_dia = df.groupby(dia)["open"].transform("first")
    retorno_sesion_pct = (df["close"] - open_dia) / open_dia * 100.0

    hora = pd.Series(df.index.hour, index=df.index)

    filtro_caida_ok = retorno_sesion_pct >= -umbral_caida
    entries = (hora == hora_entrada) & filtro_caida_ok

    trade_id = entries.cumsum()
    barras_desde_entrada = df.groupby(trade_id).cumcount()
    en_posicion = trade_id > 0

    es_hora_salida = hora == hora_salida
    salida_por_hora = es_hora_salida & en_posicion
    salida_forzada = en_posicion & (barras_desde_entrada >= hold_max)

    exits = salida_por_hora | salida_forzada

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits