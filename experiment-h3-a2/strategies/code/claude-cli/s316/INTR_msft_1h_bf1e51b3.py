import pandas as pd
import numpy as np

PARAM_SPACE = {
    "umbral_debilidad": (0.5, 3.0, "float"),
    "tercio_rango": (0.20, 0.45, "float"),
    "stop_atr": (0.5, 3.0, "float"),
    "atr_periodo": (5, 30, "int"),
    "barras_dia": (5, 9, "int"),
}


def _daily_atr(df, atr_periodo):
    # Reconstrucción de barras diarias a partir de las horarias, sin
    # usar información futura: agregamos por fecha calendario.
    fecha = df.index.normalize()
    diario_high = df["high"].groupby(fecha).max()
    diario_low = df["low"].groupby(fecha).min()
    diario_close = df["close"].groupby(fecha).last()
    prev_close = diario_close.shift(1)

    tr = pd.concat(
        [
            diario_high - diario_low,
            (diario_high - prev_close).abs(),
            (diario_low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr_diario = tr.rolling(atr_periodo, min_periods=atr_periodo).mean()
    # Mapeo hacia atrás a nivel horario: cada barra horaria usa el ATR
    # calculado con datos hasta el día ANTERIOR (evita usar el rango del
    # propio día, que todavía no está cerrado).
    atr_shift = atr_diario.shift(1)
    return fecha.map(atr_shift)


def indicators(df, umbral_debilidad, tercio_rango, stop_atr, atr_periodo, barras_dia):
    fecha = df.index.normalize()
    semana = df.index.to_period("W-FRI")

    atr_diario_por_barra = pd.Series(_daily_atr(df, atr_periodo).values, index=df.index)

    # Cierre del jueves (o última sesión previa al viernes dentro de la
    # misma semana) y rango semanal hasta ese cierre, calculados solo con
    # información ya conocida (shift, sin mirar adelante).
    dow = df.index.dayofweek  # viernes = 4
    es_viernes = dow == 4

    close_prev_dia = df.groupby(fecha)["close"].transform("last").shift(1)
    close_prev_dia = close_prev_dia.reindex(df.index)

    # Apertura semanal: primer close disponible de la semana (aprox al
    # primer open de la semana, usando solo datos pasados).
    apertura_semana = df.groupby(semana)["open"].transform("first")

    # Cierre de jueves = último close conocido de un día no-viernes dentro
    # de la semana en curso, propagado hacia adelante (ffill) hasta el
    # viernes. Se construye con datos que ya cerraron, sin adelantar info.
    es_dia_no_viernes = dow != 4
    close_dia_no_viernes = df["close"].where(
        es_dia_no_viernes & (df["close"].index.normalize() != df["close"].index.normalize().to_series().shift(-0))
    )
    # Simplificamos: close al final de cada día no-viernes.
    cierre_diario = df.groupby(fecha)["close"].transform("last")
    dia_es_viernes_flag = pd.Series(es_viernes, index=df.index)
    cierre_diario_no_viernes = cierre_diario.where(~dia_es_viernes_flag)
    cierre_jueves = cierre_diario_no_viernes.groupby(semana).ffill()
    cierre_jueves = cierre_jueves.shift(1).where(dia_es_viernes_flag).groupby(semana).ffill()

    retorno_semanal = (cierre_jueves - apertura_semana) / atr_diario_por_barra

    # Rango semanal (máx/min) hasta el cierre del jueves, propagado con
    # ffill (solo pasado) hacia las barras del viernes.
    high_diario = df.groupby(fecha)["high"].transform("max")
    low_diario = df.groupby(fecha)["low"].transform("min")
    high_diario_no_viernes = high_diario.where(~dia_es_viernes_flag)
    low_diario_no_viernes = low_diario.where(~dia_es_viernes_flag)

    max_acum = high_diario_no_viernes.groupby(semana).cummax()
    min_acum = low_diario_no_viernes.groupby(semana).cummin()
    max_semana_hasta_jueves = max_acum.groupby(semana).ffill().shift(1).where(dia_es_viernes_flag).groupby(semana).ffill()
    min_semana_hasta_jueves = min_acum.groupby(semana).ffill().shift(1).where(dia_es_viernes_flag).groupby(semana).ffill()

    rango_semanal = (max_semana_hasta_jueves - min_semana_hasta_jueves).replace(0, np.nan)
    posicion_en_rango = (cierre_jueves - min_semana_hasta_jueves) / rango_semanal

    # ATR horario para el stop, calculado con datos pasados (shift 1 barra).
    tr_horario = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - df["close"].shift(1)).abs(),
            (df["low"] - df["close"].shift(1)).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr_horario = tr_horario.rolling(atr_periodo, min_periods=atr_periodo).mean().shift(1)

    # Índice de barra dentro del día (0 = primera barra de la sesión).
    idx_barra_dia = df.groupby(fecha).cumcount()

    out = pd.DataFrame(index=df.index)
    out["retorno_semanal_atr"] = retorno_semanal
    out["posicion_en_rango_semanal"] = posicion_en_rango
    out["atr_horario"] = atr_horario
    out["idx_barra_dia"] = idx_barra_dia
    out["es_viernes"] = es_viernes.astype(float)
    out["atr_diario"] = atr_diario_por_barra
    return out


def generate_signals(df, umbral_debilidad, tercio_rango, stop_atr, atr_periodo, barras_dia):
    ind = indicators(df, umbral_debilidad, tercio_rango, stop_atr, atr_periodo, barras_dia)
    fecha = df.index.normalize()

    dow = df.index.dayofweek
    es_viernes = dow == 4

    # Barra objetivo: penúltima barra de la sesión del viernes (barras_dia
    # barras por sesión regular; la penúltima tiene índice barras_dia-2).
    idx_penultima = barras_dia - 2

    condicion_debilidad = (
        (ind["retorno_semanal_atr"] < -umbral_debilidad)
        & (ind["posicion_en_rango_semanal"] < tercio_rango)
    )

    entradas = (
        es_viernes
        & (ind["idx_barra_dia"] == idx_penultima)
        & condicion_debilidad
    )
    entradas = entradas.fillna(False).astype(bool)

    # Salida: última barra de la sesión del viernes (idx_barra_dia ==
    # barras_dia - 1), o cuando ya hay una entrada previa vigente ese
    # mismo día y se dispara el stop de ATR horario.
    es_ultima_barra = es_viernes & (ind["idx_barra_dia"] == barras_dia - 1)

    # Rastreamos el precio de entrada dentro del mismo día para el stop
    # (sin usar información futura: comparamos el low de cada barra
    # posterior contra el precio de entrada de esa misma sesión).
    precio_entrada = df["open"].where(entradas)
    precio_entrada_dia = precio_entrada.groupby(fecha).ffill()

    caida_atr = (precio_entrada_dia - df["low"]) / ind["atr_horario"]
    stop_disparado = (
        es_viernes
        & precio_entrada_dia.notna()
        & (caida_atr > stop_atr)
    )

    salidas = (es_ultima_barra | stop_disparado).fillna(False).astype(bool)

    return entradas, salidas