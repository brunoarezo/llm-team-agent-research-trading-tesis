import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "k_entrada": (1.0, 3.0, "float"),
    "k_stop_extra": (0.5, 2.5, "float"),
    "ventana_min_barras": (3, 15, "int"),
    "horas_min_restantes": (1.0, 4.0, "float"),
}

# Horario de cierre de sesion (fijo, conocido de antemano -> no es dato futuro
# del propio dataframe). Indices US (SP500, NDX) cierran a las 16:00.
_SESSION_CLOSE_HOUR = 16
_SESSION_CLOSE_MINUTE = 0
_BAR_MINUTES = 30.0


def _session_stats(df, ventana_min_barras):
    """VWAP y desviacion acumulados desde el inicio de cada sesion (causales),
    y minutos restantes hasta el cierre calculados contra un horario fijo
    (no contra el numero total de barras del dia, que solo se conoce al final)."""
    typical = (df["high"] + df["low"] + df["close"]) / 3.0
    vol = df["volume"].astype(float)
    pv = typical * vol

    day = df.index.normalize()

    cum_pv = pv.groupby(day).cumsum()
    cum_v = vol.groupby(day).cumsum()
    vwap = cum_pv / cum_v  # NaN mientras el volumen acumulado del dia sea 0

    dev2 = (df["close"] - vwap).pow(2)
    cum_dev2 = dev2.groupby(day).cumsum()
    count = df.groupby(day).cumcount() + 1  # nº de barras vistas hasta ahora, causal
    variance = cum_dev2 / count
    std = np.sqrt(variance)

    min_bars = max(1, int(round(ventana_min_barras)))
    valid = count >= min_bars
    vwap = vwap.where(valid)
    std = std.where(valid & (std > 0))

    z = (df["close"] - vwap) / std

    # Minutos restantes hasta el cierre de la sesion ACTUAL, usando solo la
    # hora del propio timestamp (pasado/presente) y una hora de cierre fija.
    close_time = day + pd.Timedelta(hours=_SESSION_CLOSE_HOUR, minutes=_SESSION_CLOSE_MINUTE)
    minutos_restantes = pd.Series(
        (close_time - df.index).total_seconds() / 60.0, index=df.index
    )

    out = pd.DataFrame(index=df.index)
    out["vwap"] = vwap
    out["std"] = std
    out["z"] = z
    out["count"] = count
    out["minutos_restantes"] = minutos_restantes
    return out


def indicators(df_a, df_b, k_entrada, k_stop_extra, ventana_min_barras, horas_min_restantes):
    stats_a = _session_stats(df_a, ventana_min_barras)
    stats_b = _session_stats(df_b, ventana_min_barras)

    idx = df_a.index.intersection(df_b.index)

    out = pd.DataFrame(index=idx)
    out["vwap_a"] = stats_a["vwap"].reindex(idx)
    out["std_a"] = stats_a["std"].reindex(idx)
    out["z_a"] = stats_a["z"].reindex(idx)
    out["count_a"] = stats_a["count"].reindex(idx)
    out["minutos_restantes_a"] = stats_a["minutos_restantes"].reindex(idx)

    out["vwap_b"] = stats_b["vwap"].reindex(idx)
    out["std_b"] = stats_b["std"].reindex(idx)
    out["z_b"] = stats_b["z"].reindex(idx)
    out["count_b"] = stats_b["count"].reindex(idx)
    out["minutos_restantes_b"] = stats_b["minutos_restantes"].reindex(idx)

    out["spread_z"] = out["z_a"] - out["z_b"]
    out["minutos_restantes_min"] = out[["minutos_restantes_a", "minutos_restantes_b"]].min(axis=1)
    out["umbral_entrada"] = k_entrada
    out["umbral_stop"] = k_entrada + k_stop_extra
    return out


def generate_signals(df_a, df_b, k_entrada, k_stop_extra, ventana_min_barras, horas_min_restantes):
    ind = indicators(df_a, df_b, k_entrada, k_stop_extra, ventana_min_barras, horas_min_restantes)
    idx = ind.index

    close_a = df_a["close"].reindex(idx)
    high_a = df_a["high"].reindex(idx)
    low_a = df_a["low"].reindex(idx)
    close_b = df_b["close"].reindex(idx)
    high_b = df_b["high"].reindex(idx)
    low_b = df_b["low"].reindex(idx)

    spread_z = ind["spread_z"]
    umbral_stop = k_entrada + k_stop_extra
    minutos_min = ind["minutos_restantes_min"]

    datos_validos = spread_z.notna()
    tiempo_ok = minutos_min >= (horas_min_restantes * 60.0)

    # Absorcion: la pata que se COMPRA cierra en la mitad superior de su rango.
    absorcion_a = close_a > (high_a + low_a) / 2.0
    absorcion_b = close_b > (high_b + low_b) / 2.0

    # Largo el spread = comprar A (deprimida vs B) y vender B.
    raw_entry_long = datos_validos & tiempo_ok & (spread_z < -k_entrada) & absorcion_a
    # Corto el spread = vender A y comprar B (deprimida vs A).
    raw_entry_short = datos_validos & tiempo_ok & (spread_z > k_entrada) & absorcion_b

    # Solo la primera señal (de cualquier lado) de cada dia.
    day = pd.Series(idx.normalize(), index=idx)
    any_signal = raw_entry_long | raw_entry_short
    rank_en_dia = any_signal.groupby(day).cumsum()
    es_primera = rank_en_dia == 1

    entry_long = raw_entry_long & es_primera
    entry_short = raw_entry_short & es_primera & (~entry_long)

    # Cierre forzado: la barra actual cae dentro de los ultimos _BAR_MINUTES
    # antes del cierre fijo de sesion. No depende de spread_z (siempre corre).
    es_ultima_barra = (minutos_min <= _BAR_MINUTES) & (minutos_min >= 0)

    exit_long_target = spread_z >= 0
    exit_long_stop = spread_z < -umbral_stop
    raw_exit_long = (datos_validos & (exit_long_target | exit_long_stop)) | es_ultima_barra

    exit_short_target = spread_z <= 0
    exit_short_stop = spread_z > umbral_stop
    raw_exit_short = (datos_validos & (exit_short_target | exit_short_stop)) | es_ultima_barra

    # Exclusividad total entre las 4 series por prioridad fija:
    # entrada_largo > entrada_corto > salida_largo > salida_corto.
    exit_long = raw_exit_long & (~entry_long) & (~entry_short)
    exit_short = raw_exit_short & (~entry_long) & (~entry_short) & (~exit_long)

    entradas_largo = entry_long.fillna(False)
    salidas_largo = exit_long.fillna(False)
    entradas_corto = entry_short.fillna(False)
    salidas_corto = exit_short.fillna(False)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto