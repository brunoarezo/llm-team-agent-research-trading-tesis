import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_ini": (5, 10, "int"),          # hora (UTC) de la primera barra de la ventana europea
    "ventana_eu_horas": (4, 12, "int"),  # duracion de la ventana europea en horas/barras
    "k_umbral": (0.0, 3.0, "float"),     # multiplicador de ATR para el umbral de desplazamiento asiatico
    "n_atr": (5, 30, "int"),             # periodo del ATR
    "hold_bars": (1, 8, "int"),          # barras que se mantiene la posicion tras la entrada
}


def _sesion_europea_indicadores(df, hora_ini, ventana_eu_horas, n_atr):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

    # Referencia de apertura de la jornada: SOLO usa la primera barra cronologica
    # de cada dia (la barra de las 00h, que siempre es anterior o igual a
    # cualquier otra barra del mismo dia), nunca datos posteriores.
    dia = df.index.floor("D")
    daily_open = open_.groupby(dia).transform("first")

    # Cierre de la barra anterior: dato estrictamente pasado.
    prev_close = close.shift(1)

    # Rango verdadero y ATR: usan high/low de la barra actual (ya conocidos al
    # cierre de la barra) y el cierre anterior; rolling es trailing -> sin fuga.
    tr = pd.concat(
        [
            (high - low).abs(),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=n_atr, min_periods=n_atr).mean()

    # Retorno acumulado de la ventana asiatica YA CERRADA: diferencia entre el
    # cierre de la barra anterior (la ultima barra asiatica cerrada antes de
    # hora_ini) y la apertura de la jornada. No usa ninguna barra con marca
    # temporal igual o posterior a la de entrada.
    asia_ret_price = prev_close - daily_open

    hora = df.index.hour
    dow = df.index.dayofweek  # lunes=0 ... domingo=6

    hora_fin = hora_ini + ventana_eu_horas
    hora_salida = min(hora_ini + 1, hora_fin)  # placeholder, se recalcula fuera

    out = pd.DataFrame(index=df.index)
    out["daily_open"] = daily_open
    out["prev_close"] = prev_close
    out["atr"] = atr
    out["asia_ret_price"] = asia_ret_price
    out["umbral_price"] = atr  # se escala por k_umbral en generate_signals
    out["hora"] = hora
    out["dow"] = dow
    out["hora_fin_ventana"] = hora_fin
    return out


def indicators(df, hora_ini, ventana_eu_horas, k_umbral, n_atr, hold_bars):
    ind = _sesion_europea_indicadores(df, hora_ini, ventana_eu_horas, n_atr)
    # Valor continuo de la condicion de entrada (asia_ret_price - k*ATR):
    # negativo => se cumple la condicion de desplazamiento asiatico bajista.
    ind["cond_valor"] = ind["asia_ret_price"] - k_umbral * ind["atr"]
    ind["hora_ini"] = hora_ini
    ind["hold_bars"] = hold_bars
    return ind


def generate_signals(df, hora_ini, ventana_eu_horas, k_umbral, n_atr, hold_bars):
    ind = _sesion_europea_indicadores(df, hora_ini, ventana_eu_horas, n_atr)

    hora = ind["hora"]
    dow = ind["dow"]
    es_mie_jue = dow.isin([2, 3])  # miercoles=2, jueves=3

    atr = ind["atr"]
    asia_ret_price = ind["asia_ret_price"]
    daily_open = ind["daily_open"]

    # Condicion de desplazamiento asiatico: solo usa asia_ret_price (derivado
    # de prev_close y daily_open, ambos estrictamente pasados) y ATR (trailing,
    # conocido al cierre de la barra de entrada). k_umbral >= 0, por lo que
    # "negativo O inferior a k_umbral*ATR" equivale exactamente a
    # asia_ret_price < k_umbral*ATR.
    umbral = k_umbral * atr
    condicion_desplazamiento = asia_ret_price < umbral

    datos_validos = atr.notna() & daily_open.notna() & asia_ret_price.notna()

    hora_fin = hora_ini + ventana_eu_horas
    hora_salida = min(hora_ini + hold_bars, hora_fin)

    entries = es_mie_jue & (hora == hora_ini) & condicion_desplazamiento & datos_validos
    exits = es_mie_jue & (hora == hora_salida)

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    entries.name = "entries"
    exits.name = "exits"
    return entries, exits