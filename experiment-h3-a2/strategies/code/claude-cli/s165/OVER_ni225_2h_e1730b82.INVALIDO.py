import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_barras_sesion": (2, 6, "int"),
    "max_dia_atr": (0.5, 4.0, "float"),
    "atr_n": (5, 40, "int"),
    "max_hold": (1, 10, "int"),
}


def _componentes(df, n_barras_sesion, atr_n):
    """Calcula, de forma causal, los bloques intermedios que usan
    indicators() y generate_signals(). No usa ninguna operación hacia
    adelante (nada de shift(-1), center=True, bfill, ni estadísticos sobre
    la serie completa)."""

    # Fecha calendario de cada barra (dato de la propia barra, no del futuro).
    fecha = pd.Series(df.index.normalize(), index=df.index)

    # Apertura del día: transform('first') toma el valor de la barra MÁS
    # ANTIGUA de cada grupo (fecha), que siempre es anterior o igual a la
    # barra actual dentro del mismo día -> no hay información futura.
    day_open = df.groupby(fecha)["open"].transform("first")
    retorno_sesion = (df["close"] - day_open) / day_open

    # Posición de la barra dentro del día: cumcount() solo mira filas ya
    # vistas (actual y anteriores) del mismo grupo -> causal.
    barra_idx_dia = df.groupby(fecha).cumcount()

    # La "última barra de la sesión de contado" se define de forma
    # estructural (el n-ésimo bloque de 2h desde que abre el día), no
    # comparando con la barra siguiente: así no depende de si, a futuro,
    # aparecen más barras ese mismo día.
    es_cierre_sesion = barra_idx_dia == (n_barras_sesion - 1)

    # Reapertura = primera barra de una fecha nueva. Se detecta mirando
    # hacia ATRÁS (fecha actual vs. fecha de la barra anterior), nunca
    # hacia adelante.
    es_reapertura = fecha.ne(fecha.shift(1))
    es_reapertura.iloc[0] = False

    # ATR diario calculado únicamente con días ya cerrados. Se agregan las
    # barras intradía a velas diarias completas (high/low/close del día),
    # se calcula el ATR diario y se retrasa una posición (shift(1)) para
    # que el valor asignado a cada barra del día D solo use información
    # de días estrictamente anteriores a D (el día D-1 ya está cerrado
    # cuando empieza D, por eso no es dato futuro).
    daily = df.groupby(fecha).agg(h=("high", "max"), l=("low", "min"), c=("close", "last"))
    daily = daily.sort_index()
    prev_close_daily = daily["c"].shift(1)
    tr = pd.concat(
        [
            daily["h"] - daily["l"],
            (daily["h"] - prev_close_daily).abs(),
            (daily["l"] - prev_close_daily).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr_daily = tr.rolling(atr_n, min_periods=atr_n).mean()
    atr_prev_por_dia = atr_daily.shift(1)
    atr_diario_prev = fecha.map(atr_prev_por_dia)

    return {
        "fecha": fecha,
        "day_open": day_open,
        "retorno_sesion": retorno_sesion,
        "barra_idx_dia": barra_idx_dia,
        "es_cierre_sesion": es_cierre_sesion,
        "es_reapertura": es_reapertura,
        "atr_diario_prev": atr_diario_prev,
    }


def indicators(df, n_barras_sesion, max_dia_atr, atr_n, max_hold):
    c = _componentes(df, n_barras_sesion, atr_n)

    out = pd.DataFrame(index=df.index)
    out["day_open"] = c["day_open"]
    out["retorno_sesion"] = c["retorno_sesion"]
    out["barra_idx_dia"] = c["barra_idx_dia"]
    out["atr_diario_prev"] = c["atr_diario_prev"]
    out["ratio_retorno_atr"] = c["retorno_sesion"].abs() / c["atr_diario_prev"].replace(0, np.nan)
    out["es_cierre_sesion"] = c["es_cierre_sesion"].astype(int)
    out["es_reapertura"] = c["es_reapertura"].astype(int)
    out["umbral_atr"] = max_dia_atr * c["atr_diario_prev"]
    return out


def generate_signals(df, n_barras_sesion, max_dia_atr, atr_n, max_hold):
    c = _componentes(df, n_barras_sesion, atr_n)

    retorno_sesion = c["retorno_sesion"]
    atr_diario_prev = c["atr_diario_prev"]
    es_cierre_sesion = c["es_cierre_sesion"]
    es_reapertura = c["es_reapertura"]

    filtro_shock = retorno_sesion.abs() <= (max_dia_atr * atr_diario_prev)
    entries = es_cierre_sesion & filtro_shock & atr_diario_prev.notna()
    entries = entries.fillna(False).astype(bool)

    # Contador de barras desde la última entrada: cumsum/cumcount solo
    # usan filas actuales y anteriores -> causal.
    grupo = entries.cumsum()
    en_posicion_iniciada = grupo > 0
    barras_desde_entrada = df.groupby(grupo).cumcount()

    # Deja de forzar la salida si ya hubo una reapertura real dentro del
    # mismo grupo (evita señales de salida redundantes tras haber cerrado).
    reapertura_acum = es_reapertura.astype(int).groupby(grupo).cumsum()
    reapertura_previa = (reapertura_acum - es_reapertura.astype(int)) > 0

    salida_por_reapertura = es_reapertura & en_posicion_iniciada
    salida_forzada = en_posicion_iniciada & (barras_desde_entrada >= max_hold) & (~reapertura_previa)

    exits = (salida_por_reapertura | salida_forzada).fillna(False).astype(bool)
    # Una barra no puede ser entrada y salida de la misma señal a la vez.
    exits = exits & ~entries

    return entries, exits