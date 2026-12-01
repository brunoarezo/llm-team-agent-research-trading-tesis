import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_n": (5, 60, "int"),
    "entry_k": (1.0, 4.0, "float"),
    "exit_k": (0.1, 2.0, "float"),
}


def _compute(df_a, df_b, vol_n, entry_k, exit_k):
    """Calcula todas las series continuas necesarias, sin usar información futura."""
    idx = df_a.index
    day = pd.Series(idx.normalize(), index=idx)

    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    ratio = log_a - log_b  # log(xauusd) - log(xagusd), spread crudo

    # r0: nivel de la ratio al cierre del ultimo bar del dia PREVIO (ancla fija, no una media).
    daily_last_ratio = ratio.groupby(day).last()
    r0_by_day = daily_last_ratio.shift(1)
    r0 = day.map(r0_by_day)

    # d_t: desplazamiento intradia respecto al ancla del dia previo
    d = ratio - r0

    # variaciones intradia de d, solo entre barras consecutivas del MISMO dia
    same_day_prev = day.eq(day.shift(1))
    diff_d = d.diff().where(same_day_prev)

    sumsq_daily = diff_d.pow(2).groupby(day).sum()
    count_daily = diff_d.groupby(day).count()

    # sigma del dia D: usa solo los vol_n dias completos ANTERIORES a D (sin fuga de info)
    sumsq_roll = sumsq_daily.rolling(vol_n, min_periods=vol_n).sum().shift(1)
    count_roll = count_daily.rolling(vol_n, min_periods=vol_n).sum().shift(1)
    sigma_by_day = np.sqrt(sumsq_roll / count_roll)
    sigma = day.map(sigma_by_day)

    z = d / sigma

    # posicion del bar dentro del dia, sin mirar al futuro (solo conteo estructural)
    pos_desde_inicio = day.groupby(day).cumcount(ascending=True)
    pos_hasta_final = day.groupby(day).cumcount(ascending=False)

    es_primera_barra = pos_desde_inicio.eq(0)
    es_ultimas_dos = pos_hasta_final.le(1)
    es_ultima_barra = pos_hasta_final.eq(0)

    barra_valida_entrada = (~es_primera_barra) & (~es_ultimas_dos)

    out = pd.DataFrame(
        {
            "log_ratio": ratio,
            "r0": r0,
            "d": d,
            "sigma": sigma,
            "z": z,
        },
        index=idx,
    )
    return out, barra_valida_entrada, es_ultima_barra


def indicators(df_a, df_b, vol_n, entry_k, exit_k):
    out, _, _ = _compute(df_a, df_b, vol_n, entry_k, exit_k)
    return out


def generate_signals(df_a, df_b, vol_n, entry_k, exit_k):
    out, barra_valida_entrada, es_ultima_barra = _compute(
        df_a, df_b, vol_n, entry_k, exit_k
    )

    d = out["d"]
    sigma = out["sigma"]
    sigma_valida = sigma.notna() & (sigma > 0)

    # Spread barato -> largo el spread (comprar xauusd / vender xagusd)
    entradas_largo = barra_valida_entrada & sigma_valida & (d < -entry_k * sigma)
    # Spread caro -> corto el spread (vender xauusd / comprar xagusd)
    entradas_corto = barra_valida_entrada & sigma_valida & (d > entry_k * sigma)

    # Realineamiento con el ancla del dia previo
    realineado = sigma_valida & (d.abs() <= exit_k * sigma)

    # Cierre forzado: ninguna posicion pasa la noche (el ancla r0 caduca al terminar el dia)
    cierre_forzado = es_ultima_barra

    # La salida de una direccion se emite en la MISMA barra (o antes) en que se abriria
    # la direccion contraria, para que un giro directo del spread nunca se pierda:
    # el termino "| entradas_corto" / "| entradas_largo" garantiza esto, y el "& ~entradas_*"
    # evita que una entrada y su propia salida coincidan en la misma barra.
    salidas_largo = ((realineado | cierre_forzado) & ~entradas_largo) | entradas_corto
    salidas_corto = ((realineado | cierre_forzado) & ~entradas_corto) | entradas_largo

    entradas_largo = entradas_largo.fillna(False)
    salidas_largo = salidas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)
    salidas_corto = salidas_corto.fillna(False)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto