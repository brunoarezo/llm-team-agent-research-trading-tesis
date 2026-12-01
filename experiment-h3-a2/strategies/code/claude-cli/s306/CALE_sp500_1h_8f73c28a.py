import pandas as pd
import numpy as np

PARAM_SPACE = {
    "umbral_ret": (0.10, 1.20, "float"),
    "atr_periodo": (10, 30, "int"),
    "stop_atr": (0.5, 3.0, "float"),
    "dia_1": (1, 5, "int"),
    "dia_2": (1, 5, "int"),
}


def _sesion_prev_return(df, atr_periodo):
    dia = df.index.normalize()
    dia_ser = pd.Series(dia, index=df.index)

    apertura_dia = df["open"].groupby(dia_ser).transform("first")
    cierre_dia = df["close"].groupby(dia_ser).transform("last")

    apertura_por_dia = apertura_dia.groupby(dia_ser).first()
    cierre_por_dia = cierre_dia.groupby(dia_ser).first()

    ret_dia = (cierre_por_dia - apertura_por_dia) / apertura_por_dia

    high_dia = df["high"].groupby(dia_ser).max()
    low_dia = df["low"].groupby(dia_ser).min()
    close_prev = cierre_por_dia.shift(1)
    tr1 = high_dia - low_dia
    tr2 = (high_dia - close_prev).abs()
    tr3 = (low_dia - close_prev).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr_diario = tr.rolling(atr_periodo, min_periods=atr_periodo).mean()

    ret_dia_shift = ret_dia.shift(1)
    atr_shift = atr_diario.shift(1)

    ret_norm_por_dia = ret_dia_shift / atr_shift.replace(0, np.nan) * cierre_por_dia.shift(1)

    ret_norm_por_dia = (ret_dia_shift * cierre_por_dia.shift(1)) / atr_shift.replace(0, np.nan)

    ret_norm_full = dia_ser.map(ret_norm_por_dia)
    ret_norm_full.index = df.index

    primera_barra_dia = (dia_ser != dia_ser.shift(1))
    primera_barra_dia.index = df.index

    apertura_dia_full = dia_ser.map(apertura_por_dia)
    apertura_dia_full.index = df.index

    return ret_norm_full, primera_barra_dia, apertura_dia_full, dia_ser


def indicators(df, umbral_ret, atr_periodo, stop_atr, dia_1, dia_2):
    ret_norm_full, primera_barra_dia, apertura_dia_full, dia_ser = _sesion_prev_return(df, atr_periodo)

    dow = df.index.dayofweek + 1
    dow_ser = pd.Series(dow, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["ret_prev_sesion_norm_atr"] = ret_norm_full
    out["primera_barra_sesion"] = primera_barra_dia.astype(float)
    out["dia_semana"] = dow_ser.astype(float)
    out["umbral_ret_neg"] = -float(umbral_ret)
    out["apertura_sesion"] = apertura_dia_full
    return out


def generate_signals(df, umbral_ret, atr_periodo, stop_atr, dia_1, dia_2):
    ind = indicators(df, umbral_ret, atr_periodo, stop_atr, dia_1, dia_2)

    dias_validos = set()
    d1 = int(round(dia_1))
    d2 = int(round(dia_2))
    if 1 <= d1 <= 5:
        dias_validos.add(d1)
    if 1 <= d2 <= 5:
        dias_validos.add(d2)

    primera_barra = ind["primera_barra_sesion"].astype(bool)
    dia_ok = ind["dia_semana"].isin(dias_validos)
    debilidad_prev = ind["ret_prev_sesion_norm_atr"] < -float(umbral_ret)

    entries = (primera_barra & dia_ok & debilidad_prev).fillna(False)

    dia_ser = df.index.normalize()
    dia_ser = pd.Series(dia_ser, index=df.index)
    ultima_barra_dia = (dia_ser != dia_ser.shift(-1).where(dia_ser.shift(-1).notna(), dia_ser))
    es_ultima_del_dia = dia_ser != dia_ser.shift(-1)
    es_ultima_del_dia = es_ultima_del_dia.fillna(True)

    entry_price = pd.Series(np.nan, index=df.index)
    entry_price[entries] = df["close"][entries]
    entry_price_prop = entry_price.groupby(dia_ser).ffill()

    high_dia = df["high"].groupby(dia_ser).cummax()
    tr_prev_close = df["close"].groupby(dia_ser).shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - tr_prev_close).abs()
    tr3 = (df["low"] - tr_prev_close).abs()
    tr_hora = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr_hora = tr_hora.rolling(int(atr_periodo), min_periods=int(atr_periodo)).mean()

    en_posicion = entry_price_prop.notna() & (entry_price_prop.groupby(dia_ser).cumcount() >= 0)
    tuvo_entrada_hoy = entries.groupby(dia_ser).cummax().astype(bool)

    stop_nivel = entry_price_prop - float(stop_atr) * atr_hora
    stop_hit = tuvo_entrada_hoy & (df["low"] <= stop_nivel) & entry_price_prop.notna()

    exits = (es_ultima_del_dia & tuvo_entrada_hoy) | stop_hit
    exits = exits.fillna(False)

    entries = entries.reindex(df.index).fillna(False).astype(bool)
    exits = exits.reindex(df.index).fillna(False).astype(bool)

    return entries, exits