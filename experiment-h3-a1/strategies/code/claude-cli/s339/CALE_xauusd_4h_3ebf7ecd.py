import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hold_bars": (3, 10, "int"),
    "umbral_ret": (-0.01, 0.01, "float"),
    "take_mult": (0.5, 3.0, "float"),
    "atr_periodo": (5, 30, "int"),
}


def _atr_diario(df, atr_periodo):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    n_bars = max(int(round(atr_periodo)), 1)
    atr = tr.rolling(n_bars, min_periods=1).mean()
    return atr


def indicators(df, hold_bars, umbral_ret, take_mult, atr_periodo):
    dia = df.index.normalize()
    dow = df.index.dayofweek

    # cierre diario materializado: último cierre observado de cada día,
    # propagado a la barra siguiente para no usar información futura
    cierre_dia = df["close"].groupby(dia).transform("last")
    dia_serie = pd.Series(dia, index=df.index)
    cambio_dia = dia_serie.ne(dia_serie.shift(1))
    primer_close_dia = df["close"].where(cambio_dia)
    dia_actual_id = pd.Series(np.where(cambio_dia, np.arange(len(df)), np.nan), index=df.index)
    dia_actual_id = dia_actual_id.ffill()

    cierre_dia_prev = df.groupby(dia)["close"].last()
    idx_dias = cierre_dia_prev.index
    ret_dia_ant = cierre_dia_prev.pct_change().shift(1)
    ret_dia_ant_por_dia = ret_dia_ant.reindex(idx_dias)

    ret_dia_anterior = dia_serie.map(ret_dia_ant_por_dia)

    numero_barra_dia = df.groupby(dia).cumcount()

    atr_diario = _atr_diario(df.groupby(dia).agg(
        high=("high", "max"), low=("low", "min"), close=("close", "last")
    ), atr_periodo)
    atr_diario_por_dia = atr_diario.reindex(idx_dias).shift(1)
    atr_asignado = dia_serie.map(atr_diario_por_dia)

    out = pd.DataFrame(index=df.index)
    out["dow"] = dow
    out["ret_dia_anterior"] = ret_dia_anterior.values
    out["numero_barra_dia"] = numero_barra_dia.values
    out["atr_diario_prev"] = atr_asignado.values
    out["umbral_ret"] = umbral_ret
    out["hold_bars"] = hold_bars
    out["take_mult"] = take_mult
    return out


def generate_signals(df, hold_bars, umbral_ret, take_mult, atr_periodo):
    ind = indicators(df, hold_bars, umbral_ret, take_mult, atr_periodo)

    dias_operados = {1, 2}  # martes, miercoles

    es_dia_operado = ind["dow"].isin(dias_operados)
    es_primera_barra_dia = ind["numero_barra_dia"] == 0
    condicion_ret = ind["ret_dia_anterior"] < umbral_ret

    entries = (es_dia_operado & es_primera_barra_dia & condicion_ret).fillna(False)

    dia = df.index.normalize()
    dia_serie = pd.Series(dia, index=df.index)

    entry_price = df["open"].where(entries)
    entry_price_prop = entry_price.groupby(dia_serie).transform(
        lambda s: s.ffill()
    )
    dia_entrada = dia_serie.where(entries).groupby(dia_serie).transform(
        lambda s: s.ffill()
    )
    en_posicion_dia = dia_serie.eq(dia_serie).where(entries).groupby(dia_serie).transform("first")

    entrada_activa = entries.groupby(dia_serie).cumsum() > 0

    n_hold = max(int(round(hold_bars)), 1)
    barra_relativa = ind["numero_barra_dia"] - ind["numero_barra_dia"].where(entries).groupby(dia_serie).transform("first")
    salida_por_tiempo = entrada_activa & (barra_relativa >= n_hold)

    ret_desde_entrada = (df["close"] - entry_price_prop) / entry_price_prop
    atr_ref = ind["atr_diario_prev"].groupby(dia_serie).transform("first")
    salida_por_take = entrada_activa & (ret_desde_entrada >= take_mult * atr_ref / entry_price_prop)

    exits = (salida_por_tiempo | salida_por_take.fillna(False)) & entrada_activa
    exits = exits.fillna(False)

    entries = entries.reindex(df.index, fill_value=False)
    exits = exits.reindex(df.index, fill_value=False)

    return entries, exits