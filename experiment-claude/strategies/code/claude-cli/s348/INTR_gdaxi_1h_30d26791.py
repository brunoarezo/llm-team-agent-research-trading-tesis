import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (14, 16, "int"),
    "k": (0.3, 2.5, "float"),
    "periodo_atr": (3, 12, "int"),
    "hora_inicio_mañana": (8, 10, "int"),
}


def _sesion_fecha(df):
    return df.index.normalize()


def indicators(df, hora_entrada, k, periodo_atr, hora_inicio_mañana):
    fecha = _sesion_fecha(df)
    hora = df.index.hour

    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(periodo_atr, min_periods=periodo_atr).mean()

    es_mañana = (hora >= hora_inicio_mañana) & (hora < hora_entrada)

    df_tmp = pd.DataFrame(index=df.index)
    df_tmp["fecha"] = fecha
    df_tmp["close"] = df["close"]
    df_tmp["high"] = df["high"]
    df_tmp["open"] = df["open"]
    df_tmp["atr"] = atr
    df_tmp["es_mañana"] = es_mañana

    retorno_acumulado_mañana = pd.Series(np.nan, index=df.index)
    max_mañana = pd.Series(np.nan, index=df.index)
    atr_al_inicio_mañana = pd.Series(np.nan, index=df.index)

    for f, grupo in df_tmp.groupby("fecha"):
        mañana = grupo[grupo["es_mañana"]]
        if mañana.empty:
            continue
        primer_open = mañana["open"].iloc[0]
        # retorno acumulado y máximo usando SOLO barras de mañana ya cerradas,
        # calculado de forma expansiva (sin usar el futuro de la propia mañana)
        ret_exp = (mañana["close"] / primer_open) - 1.0
        max_exp = mañana["high"].cummax()
        atr_exp = mañana["atr"]

        idx_grupo = grupo.index
        ultimo_idx_mañana = mañana.index[-1]
        # Estos valores (cerrados al final de la mañana) se propagan hacia
        # adelante solo dentro del mismo día, a partir de la barra siguiente.
        pos_en_dia = idx_grupo.get_indexer([ultimo_idx_mañana])[0]
        if pos_en_dia + 1 < len(idx_grupo):
            idx_siguiente = idx_grupo[pos_en_dia + 1:]
            retorno_acumulado_mañana.loc[idx_siguiente] = ret_exp.iloc[-1]
            max_mañana.loc[idx_siguiente] = max_exp.iloc[-1]
            atr_al_inicio_mañana.loc[idx_siguiente] = atr_exp.iloc[-1]

    umbral_debilidad = -k * atr_al_inicio_mañana / df["close"].abs().replace(0, np.nan)

    salida = pd.DataFrame(index=df.index)
    salida["retorno_acumulado_mañana"] = retorno_acumulado_mañana
    salida["max_mañana"] = max_mañana
    salida["atr_mañana"] = atr_al_inicio_mañana
    salida["umbral_debilidad"] = umbral_debilidad
    salida["hora"] = hora
    salida["fecha"] = fecha
    return salida


def generate_signals(df, hora_entrada, k, periodo_atr, hora_inicio_mañana):
    ind = indicators(df, hora_entrada, k, periodo_atr, hora_inicio_mañana)
    hora = df.index.hour
    fecha = _sesion_fecha(df)

    es_barra_entrada = hora == hora_entrada
    debilidad = ind["retorno_acumulado_mañana"] < ind["umbral_debilidad"]

    entries = (es_barra_entrada & debilidad).fillna(False)
    entries = entries.reindex(df.index, fill_value=False)

    exits = pd.Series(False, index=df.index)

    for f, idx_grupo in pd.Series(fecha, index=df.index).groupby(fecha).groups.items():
        idx_grupo = df.index[df.index.isin(idx_grupo)]
        if len(idx_grupo) == 0:
            continue
        ultima_barra_dia = idx_grupo[-1]
        exits.loc[ultima_barra_dia] = True

        max_mañana_dia = ind.loc[idx_grupo, "max_mañana"]
        recupera_max = df.loc[idx_grupo, "close"] >= max_mañana_dia
        exits.loc[idx_grupo] = exits.loc[idx_grupo] | recupera_max.fillna(False)

    exits = exits.reindex(df.index, fill_value=False)

    return entries, exits