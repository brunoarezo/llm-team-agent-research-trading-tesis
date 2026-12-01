import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "tolerancia_suelo": (0.05, 0.5, "float"),
    "cierre_min": (0.3, 0.9, "float"),
    "tenencia": (2, 6, "int"),
}


def _atr(df, periodo=20):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(periodo, min_periods=periodo).mean()
    return atr.shift(1)


def _broker_day(index):
    # El dia de broker empieza a las 02:00. Las barras entre 00:00 y 01:59
    # pertenecen al dia de broker anterior.
    shifted = index - pd.Timedelta(hours=2)
    return shifted.normalize()


def indicators(df, tolerancia_suelo, cierre_min, tenencia):
    idx = df.index
    atr20 = _atr(df, 20)

    broker_day = _broker_day(idx)
    day_codes = pd.Series(broker_day, index=idx)

    # suelo_dia: minimo del low desde las 02:00 del dia de broker en curso
    # hasta la barra ANTERIOR a la actual (sin incluir la barra actual).
    low_prev = df["low"].shift(1)
    grp = low_prev.groupby(day_codes.values)
    suelo_dia = grp.cummin()

    # contador de barras ya cerradas desde el inicio del dia de broker
    # (excluyendo la barra actual) para exigir al menos 3.
    barras_previas = day_codes.groupby(day_codes.values).cumcount()

    hora = idx.hour
    es_hora_decision = pd.Series(
        np.isin(hora, [14, 16, 18, 20]), index=idx
    )

    rango = df["high"] - df["low"]
    cierre_rel = (df["close"] - df["low"]) / rango.replace(0, np.nan)

    out = pd.DataFrame(index=idx)
    out["atr20"] = atr20
    out["suelo_dia"] = suelo_dia
    out["barras_previas_dia"] = barras_previas
    out["es_hora_decision"] = es_hora_decision
    out["cierre_rel"] = cierre_rel
    out["toca_suelo"] = df["low"] <= (suelo_dia + tolerancia_suelo * atr20)
    out["no_rompe_suelo"] = df["close"] > suelo_dia
    out["cierre_fuerte"] = cierre_rel >= cierre_min
    return out


def generate_signals(df, tolerancia_suelo, cierre_min, tenencia):
    ind = indicators(df, tolerancia_suelo, cierre_min, tenencia)
    n = len(df)
    idx = df.index

    atr20 = ind["atr20"].values
    suelo_dia = ind["suelo_dia"].values
    barras_previas = ind["barras_previas_dia"].values
    es_hora_decision = ind["es_hora_decision"].values
    toca_suelo = ind["toca_suelo"].values
    no_rompe_suelo = ind["no_rompe_suelo"].values
    cierre_fuerte = ind["cierre_fuerte"].values

    close = df["close"].values
    hour = idx.hour.values

    condicion_entrada_base = (
        es_hora_decision
        & (barras_previas >= 3)
        & ~np.isnan(atr20)
        & ~np.isnan(suelo_dia)
        & toca_suelo
        & no_rompe_suelo
        & cierre_fuerte
    )

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    en_posicion = False
    barras_en_posicion = 0
    suelo_congelado = np.nan
    atr_congelado = np.nan
    pendiente_cierre_medianoche = False

    for i in range(n):
        if en_posicion:
            barras_en_posicion += 1
            nivel_stop = suelo_congelado - 0.25 * atr_congelado
            cae_bajo_nivel = close[i] < nivel_stop
            cumple_tenencia = barras_en_posicion >= tenencia
            debe_salir = cae_bajo_nivel or cumple_tenencia

            if pendiente_cierre_medianoche:
                exits[i] = True
                en_posicion = False
                barras_en_posicion = 0
                pendiente_cierre_medianoche = False
                continue

            if debe_salir:
                if hour[i] == 0:
                    # Si la salida cae en la barra de 00:00, se liquida
                    # en la barra de 02:00 (la siguiente).
                    pendiente_cierre_medianoche = True
                else:
                    exits[i] = True
                    en_posicion = False
                    barras_en_posicion = 0
            continue

        if not en_posicion and condicion_entrada_base[i]:
            entries[i] = True
            en_posicion = True
            barras_en_posicion = 0
            suelo_congelado = suelo_dia[i]
            atr_congelado = atr20[i]

    entries_s = pd.Series(entries, index=idx)
    exits_s = pd.Series(exits, index=idx)
    return entries_s, exits_s