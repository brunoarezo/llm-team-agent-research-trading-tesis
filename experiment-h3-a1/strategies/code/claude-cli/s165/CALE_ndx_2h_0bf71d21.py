import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "dias_semana_fin": (0, 4, "int"),      # 0=lunes ... 4=viernes; se opera desde lunes(0) hasta este día inclusive
    "umbral_retorno": (-0.05, 0.05, "float"),  # umbral sobre el retorno jueves->viernes anterior (0.0 = cierre semanal débil)
    "hold_bars": (1, 6, "int"),            # nº de barras de 2h que se mantiene la posición tras la entrada
}


def _weekly_return_signal(df):
    """
    Calcula, para cada barra, el retorno cierre_viernes / cierre_jueves de la
    semana ANTERIOR ya cerrada, disponible antes de la apertura de mercado del
    día en curso (nunca usa información del propio día en curso ni de días
    posteriores).
    """
    close = df["close"]
    day_key = df.index.normalize()  # timestamp a medianoche de cada barra -> agrupa por día natural

    # Cierre diario: última barra observada de cada día natural.
    daily_close = close.groupby(day_key).last().sort_index()

    # Retorno día a día (usa solo el cierre del día y el del día previo, ambos pasados/presentes).
    daily_ret = daily_close.pct_change()

    weekday = daily_close.index.dayofweek  # 0=lunes ... 4=viernes
    friday_ret = daily_ret.where(weekday == 4)          # solo definido en los viernes
    friday_ret_ffill = friday_ret.ffill()               # arrastra el último viernes conocido hacia adelante

    # Se desplaza una posición hacia adelante (día siguiente disponible) para
    # que el propio viernes no use su retorno todavía no cerrado en su propia
    # sesión, sino el de la semana previa; y para que lunes/martes reciban
    # exactamente el retorno del viernes ya cerrado.
    weekly_signal_daily = friday_ret_ffill.shift(1)

    mapped = weekly_signal_daily.reindex(day_key).to_numpy()
    return pd.Series(mapped, index=df.index, dtype=float)


def indicators(df, dias_semana_fin, umbral_retorno, hold_bars):
    weekly_ret = _weekly_return_signal(df)
    dow = pd.Series(df.index.dayofweek, index=df.index)
    hour = pd.Series(df.index.hour, index=df.index)

    bloque_apertura = (hour == 14).astype(int)
    dia_objetivo = (dow <= dias_semana_fin).astype(int)

    out = pd.DataFrame(
        {
            "retorno_semanal_previo": weekly_ret,
            "dia_semana": dow.astype(float),
            "bloque_apertura_sesion": bloque_apertura.astype(float),
            "dia_objetivo": dia_objetivo.astype(float),
            "umbral_retorno_ref": umbral_retorno,
            "hold_bars_ref": float(hold_bars),
        },
        index=df.index,
    )
    return out


def generate_signals(df, dias_semana_fin, umbral_retorno, hold_bars):
    weekly_ret = _weekly_return_signal(df)
    dow = pd.Series(df.index.dayofweek, index=df.index)
    hour = pd.Series(df.index.hour, index=df.index)

    es_bloque_apertura = hour == 14
    es_dia_objetivo = dow <= dias_semana_fin
    cierre_semanal_debil = weekly_ret < umbral_retorno
    tiene_dato = weekly_ret.notna()

    entries = es_bloque_apertura & es_dia_objetivo & cierre_semanal_debil & tiene_dato
    entries = entries.fillna(False).astype(bool)

    exits = entries.shift(hold_bars)
    exits = exits.fillna(False).astype(bool)

    return entries, exits