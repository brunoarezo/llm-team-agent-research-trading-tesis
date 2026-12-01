import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "sem_bars": (20, 40, "int"),
    "pos_umbral": (0.20, 0.45, "float"),
    "ma_len": (50, 250, "int"),
    "hold_bars": (4, 14, "int"),
    "stop_atr": (0.5, 3.0, "float"),
}


def _atr(df, n):
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(n, min_periods=n).mean()


def indicators(df, sem_bars, pos_umbral, ma_len, hold_bars, stop_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    high_sem = high.rolling(sem_bars, min_periods=sem_bars).max()
    low_sem = low.rolling(sem_bars, min_periods=sem_bars).min()
    rango_sem = high_sem - low_sem

    posicion_cierre = (close - low_sem) / rango_sem.replace(0, np.nan)

    ma = close.rolling(ma_len, min_periods=ma_len).mean()

    atr_n = max(5, int(round(sem_bars / 2)))
    atr = _atr(df, atr_n)

    stop_level = low_sem - stop_atr * atr

    tendencia_alcista = (close > ma).astype(float)

    out = pd.DataFrame(index=df.index)
    out["high_sem"] = high_sem
    out["low_sem"] = low_sem
    out["rango_sem"] = rango_sem
    out["posicion_cierre"] = posicion_cierre
    out["ma"] = ma
    out["atr"] = atr
    out["stop_level"] = stop_level
    out["tendencia_alcista"] = tendencia_alcista
    out["pos_umbral"] = pos_umbral
    return out


def generate_signals(df, sem_bars, pos_umbral, ma_len, hold_bars, stop_atr):
    ind = indicators(df, sem_bars, pos_umbral, ma_len, hold_bars, stop_atr)
    n = len(df)

    idx = df.index
    dow = idx.dayofweek  # 0=lunes ... 4=viernes
    dow_series = pd.Series(dow, index=idx)

    es_ultimo_dia_habil_semana = dow_series >= 4  # viernes; si no hay viernes en semana (festivo), el jueves lo cubre abajo
    # detectar la última barra horaria observada de cada día: comparamos con el dia de la barra siguiente
    dia = idx.normalize()
    dia_siguiente = pd.Series(dia, index=idx).shift(-1)
    es_ultima_barra_del_dia = (dia_siguiente != pd.Series(dia, index=idx)) | dia_siguiente.isna()
    # nota: shift(-1) aqui es solo sobre la etiqueta de fecha para detectar cambio de dia, no usa
    # informacion del precio futuro; es equivalente a "esta barra cierra el dia calendario actual".

    # dia de la semana de cada fecha calendario, para detectar el ultimo dia habil (viernes u otro si no hay datos el viernes)
    fecha_semana = idx.to_period("W")
    fecha_semana_series = pd.Series(fecha_semana, index=idx)
    dia_de_cada_fecha = pd.Series(dia, index=idx)
    # último día calendario presente en cada semana, calculado de forma causal (expandiendo) no es trivial sin
    # mirar al futuro; en su lugar usamos directamente "es viernes y es la última barra observada de ese día"
    # como definición operativa de cierre semanal, y si no hubiera barras el viernes, cae naturalmente
    # el jueves al ser el último día con barras antes del salto de fin de semana (gap dayofweek).
    dow_next_bar = dow_series.shift(-1)
    salto_fin_de_semana = (dow_next_bar - dow_series) != 1
    salto_fin_de_semana = salto_fin_de_semana.fillna(True)
    es_cierre_semanal = salto_fin_de_semana & es_ultima_barra_del_dia

    posicion_cierre = ind["posicion_cierre"]
    tendencia_alcista = ind["tendencia_alcista"] > 0.5

    condicion_entrada = (
        es_cierre_semanal
        & (posicion_cierre < pos_umbral)
        & tendencia_alcista
        & posicion_cierre.notna()
        & ind["ma"].notna()
    )

    entries = pd.Series(False, index=idx)
    exits = pd.Series(False, index=idx)

    entry_positions = np.where(condicion_entrada.to_numpy())[0]

    en_posicion = False
    barras_restantes = 0
    nivel_stop = np.nan
    low_pos = df["low"].to_numpy()
    entry_set = set(entry_positions.tolist())

    for i in range(n):
        if not en_posicion and i in entry_set:
            entries.iloc[i] = True
            en_posicion = True
            barras_restantes = hold_bars
            nivel_stop = ind["stop_level"].iloc[i]
            continue

        if en_posicion:
            stop_tocado = (not math.isnan(nivel_stop)) and (low_pos[i] < nivel_stop)
            barras_restantes -= 1
            if stop_tocado or barras_restantes <= 0:
                exits.iloc[i] = True
                en_posicion = False
                barras_restantes = 0
                nivel_stop = np.nan

    return entries, exits