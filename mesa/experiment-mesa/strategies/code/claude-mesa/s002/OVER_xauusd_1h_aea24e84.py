import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "caida_min": (2, 20, "int"),
    "act_min": (0.5, 1.5, "float"),
    "hold_barras": (1, 5, "int"),
}


def _broker_hour(df):
    return pd.Series(df.index.hour, index=df.index)


def _day_id(hour):
    # Un nuevo dia del broker empieza en la hora 1 (la hora 0 no existe
    # en este instrumento). cumsum() sobre el flag "hora==1" es causal:
    # solo usa la hora de la barra actual, nunca informacion futura.
    return hour.eq(1).cumsum()


def indicators(df, caida_min, act_min, hold_barras):
    close = df["close"]
    volume = df["volume"]
    hour = _broker_hour(df)
    day_id = _day_id(hour)

    # ref[d] = close de la hora 23 del dia habil ANTERIOR del broker.
    # 1) Por cada dia_id tomamos su propio cierre de hora 23 (informacion
    #    de ESE mismo dia, nada futuro respecto a si misma).
    # 2) shift(1) sobre la serie ya colapsada por dia (una fila por dia)
    #    desplaza ese valor UN dia hacia adelante en el tiempo: la barra
    #    del dia d recibe el cierre de hora23 del dia d-1, que ya ocurrio
    #    antes de que empiece el dia d. Es shift positivo (pasado -> hoy),
    #    no shift(-n).
    hour23_close = close.where(hour.eq(23))
    day_ref = hour23_close.groupby(day_id).last()
    day_ref_prev = day_ref.shift(1)
    ref = day_id.map(day_ref_prev)

    close_vs_ref_bps = (close - ref) / ref * 10000.0

    # act[t] = volumen de tics de la barra / mediana del volumen de la
    # MISMA hora del broker en los 20 dias habiles previos.
    # shift(1) dentro de cada grupo-hora excluye la barra actual antes de
    # calcular la mediana rolling: solo mira barras anteriores de esa
    # misma hora, nunca la propia barra ni barras futuras.
    def _past_median(s):
        return s.shift(1).rolling(20, min_periods=5).median()

    med_same_hour = volume.groupby(hour, group_keys=False).apply(_past_median)
    act = volume / med_same_hour

    out = pd.DataFrame(
        {
            "ref": ref,
            "close_vs_ref_bps": close_vs_ref_bps,
            "act": act,
        },
        index=df.index,
    )
    # Los parametros no alteran el calculo de los indicadores continuos
    # (son umbrales que se aplican despues, en generate_signals), pero se
    # declaran explicitamente para cumplir el contrato.
    _ = (caida_min, act_min, hold_barras)
    return out


def generate_signals(df, caida_min, act_min, hold_barras):
    close = df["close"]
    hour = _broker_hour(df)
    day_id = _day_id(hour)

    ind = indicators(df, caida_min, act_min, hold_barras)
    ref = ind["ref"]
    bps = ind["close_vs_ref_bps"]
    act = ind["act"]

    en_ventana = hour.isin([1, 2, 3, 4])
    valido = ref.notna() & act.notna()

    cond = (
        en_ventana
        & valido
        & (bps <= -float(caida_min))
        & (act >= float(act_min))
    )

    # Una sola entrada por dia habil del broker: la primera barra de la
    # ventana (horas 1-4) que cumple la condicion ese dia.
    cond_rank_en_dia = cond.groupby(day_id).cumsum()
    entries = cond & cond_rank_en_dia.eq(1)

    # Salida: a la hold_barras-esima barra tras la señal, o antes si el
    # cierre alcanza/supera la referencia previa al corte.
    n = len(df)
    pos = np.arange(n)
    entry_pos = pd.Series(np.where(entries.to_numpy(), pos, np.nan), index=df.index)
    # ffill: para cada barra, posicion de la ULTIMA entrada ya ocurrida
    # (solo pasado, es causal).
    last_entry_pos = entry_pos.ffill()
    tiene_entrada_previa = last_entry_pos.notna()

    bars_since_entry = pos - last_entry_pos.to_numpy()
    salida_tiempo = tiene_entrada_previa & (bars_since_entry >= hold_barras)

    salida_anticipada = tiene_entrada_previa & valido & (close >= ref)

    exits = salida_tiempo | salida_anticipada
    exits = exits & tiene_entrada_previa

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits