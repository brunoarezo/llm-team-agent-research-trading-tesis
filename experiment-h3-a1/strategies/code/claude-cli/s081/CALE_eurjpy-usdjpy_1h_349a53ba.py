import numpy as np
import pandas as pd

PARAM_SPACE = {
    "n_std": (10, 60, "int"),
    "umbral": (0.3, 2.5, "float"),
    "hold_bars": (2, 24, "int"),
    "dia_objetivo": (0, 4, "int"),
}


def _spread_diario(df_a, df_b):
    log_spread = np.log(df_a["close"]) - np.log(df_b["close"])
    dia = log_spread.index.normalize()
    primero_por_dia = log_spread.groupby(dia).transform("first")
    ultimo_por_dia = log_spread.groupby(dia).transform("last")
    return log_spread, dia, primero_por_dia, ultimo_por_dia


def indicators(df_a, df_b, n_std, umbral, hold_bars, dia_objetivo):
    idx = df_a.index

    log_spread, dia, primero_por_dia, ultimo_por_dia = _spread_diario(df_a, df_b)

    # Retorno del spread agregado a lo largo del día natural (usa solo barras ya cerradas de ese día).
    ret_intradia_spread = log_spread - primero_por_dia

    # Retorno del día completo, disponible únicamente una vez cerrado ese día calendario.
    # Se obtiene tomando el último valor de ret_intradia_spread por día y desplazándolo
    # un día natural hacia adelante para que quede disponible al abrir el día siguiente.
    ret_diario_cierre = ret_intradia_spread.groupby(dia).transform("last")
    fecha_dia = pd.Series(dia, index=idx)
    dias_unicos = fecha_dia.drop_duplicates().reset_index(drop=True)
    # Serie con un valor por día (retorno cerrado de ese día), indexada por fecha del día.
    ret_por_dia = ret_diario_cierre.groupby(dia).first()
    ret_por_dia.index = pd.to_datetime(ret_por_dia.index)
    ret_por_dia = ret_por_dia.sort_index()

    # Retorno del día previo ya cerrado, asignado al día siguiente (sin usar información futura).
    ret_dia_previo_por_dia = ret_por_dia.shift(1)

    # Desviación típica de los retornos diarios de spread de las últimas n_std sesiones cerradas
    # (excluye el día en curso: se calcula sobre la serie ya desplazada un día).
    std_diaria_por_dia = ret_dia_previo_por_dia.rolling(n_std, min_periods=n_std).std()

    # Mapear estos valores por día de vuelta a las barras horarias del día objetivo.
    fecha_dia_norm = fecha_dia.values
    ret_dia_previo = pd.Series(
        ret_dia_previo_por_dia.reindex(fecha_dia_norm).values, index=idx
    )
    std_diaria = pd.Series(
        std_diaria_por_dia.reindex(fecha_dia_norm).values, index=idx
    )

    z_dia_previo = ret_dia_previo / std_diaria.replace(0.0, np.nan)

    # Retorno del spread desde la apertura de la posición (aproximado por el retorno intradía
    # acumulado desde la primera barra del día objetivo, útil como proxy continuo de reversión).
    ret_desde_apertura_dia = ret_intradia_spread

    dow = pd.Series(idx.dayofweek, index=idx)
    es_primera_barra_dia = (dia.values != np.roll(dia.values, 1)) | (
        np.arange(len(idx)) == 0
    )
    es_primera_barra_dia = pd.Series(es_primera_barra_dia, index=idx)

    out = pd.DataFrame(index=idx)
    out["log_spread"] = log_spread
    out["ret_dia_previo"] = ret_dia_previo
    out["std_diaria_n"] = std_diaria
    out["z_dia_previo"] = z_dia_previo
    out["ret_desde_apertura_dia"] = ret_desde_apertura_dia
    out["dow"] = dow
    out["es_primera_barra_dia"] = es_primera_barra_dia.astype(float)
    return out


def generate_signals(df_a, df_b, n_std, umbral, hold_bars, dia_objetivo):
    ind = indicators(df_a, df_b, n_std, umbral, hold_bars, dia_objetivo)
    idx = df_a.index
    n = len(idx)

    es_dia_objetivo = ind["dow"] == dia_objetivo
    es_disparo = es_dia_objetivo & (ind["es_primera_barra_dia"] == 1.0)

    z = ind["z_dia_previo"]
    ret_prev = ind["ret_dia_previo"]

    valido = z.notna() & ret_prev.notna()

    condicion_barato = valido & es_disparo & (z < -umbral)
    condicion_caro = valido & es_disparo & (z > umbral)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    ret_intradia = ind["ret_desde_apertura_dia"].values
    ret_prev_arr = ret_prev.values
    barato_arr = condicion_barato.values
    caro_arr = condicion_caro.values

    en_largo = False
    en_corto = False
    barras_desde_entrada = 0
    ret_entrada_ref = 0.0
    idx_entrada = -1

    for i in range(n):
        if en_largo:
            barras_desde_entrada += 1
            ret_actual = ret_intradia[i] - ret_intradia[idx_entrada]
            reversion = -ret_actual
            umbral_reversion = abs(ret_entrada_ref)
            salir = (barras_desde_entrada >= hold_bars) or (
                np.isfinite(umbral_reversion)
                and reversion > umbral_reversion
                and umbral_reversion > 0
            )
            if salir:
                salidas_largo.iloc[i] = True
                en_largo = False

        elif en_corto:
            barras_desde_entrada += 1
            ret_actual = ret_intradia[i] - ret_intradia[idx_entrada]
            reversion = ret_actual
            umbral_reversion = abs(ret_entrada_ref)
            salir = (barras_desde_entrada >= hold_bars) or (
                np.isfinite(umbral_reversion)
                and reversion > umbral_reversion
                and umbral_reversion > 0
            )
            if salir:
                salidas_corto.iloc[i] = True
                en_corto = False

        if not en_largo and not en_corto:
            if barato_arr[i]:
                entradas_largo.iloc[i] = True
                en_largo = True
                barras_desde_entrada = 0
                ret_entrada_ref = ret_prev_arr[i]
                idx_entrada = i
            elif caro_arr[i]:
                entradas_corto.iloc[i] = True
                en_corto = True
                barras_desde_entrada = 0
                ret_entrada_ref = ret_prev_arr[i]
                idx_entrada = i

    # Cerrar posiciones abiertas al final de la serie.
    if en_largo:
        salidas_largo.iloc[-1] = True
    if en_corto:
        salidas_corto.iloc[-1] = True

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto