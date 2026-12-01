import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_vol": (10, 40, "int"),
    "z_entrada": (0.5, 2.5, "float"),
    "barras_excluidas_inicio": (1, 3, "int"),
    "barras_excluidas_fin": (1, 4, "int"),
}


def _session_id(index):
    return pd.Series(index.date, index=index)


def indicators(df, n_vol, z_entrada, barras_excluidas_inicio, barras_excluidas_fin):
    close = df["close"]
    sesion = _session_id(df.index)

    ret_barra = close.groupby(sesion).pct_change()

    apertura = close.groupby(sesion).transform("first")
    ret_apertura = close / apertura - 1.0

    vol_barra = ret_barra.groupby(sesion).transform(
        lambda s: s.rolling(n_vol, min_periods=2).std()
    )

    barra_num = sesion.groupby(sesion).cumcount()
    n_transcurridas = (barra_num + 1).astype(float)

    vol_escalada = vol_barra * np.sqrt(n_transcurridas)
    vol_escalada = vol_escalada.replace(0.0, np.nan)

    ret_normalizado = ret_apertura / vol_escalada

    barras_por_sesion = sesion.groupby(sesion).transform("count")
    barras_restantes = barras_por_sesion - (barra_num + 1)

    out = pd.DataFrame(index=df.index)
    out["ret_apertura"] = ret_apertura
    out["vol_escalada"] = vol_escalada
    out["ret_normalizado"] = ret_normalizado
    out["barra_num"] = barra_num
    out["barras_restantes"] = barras_restantes
    return out


def generate_signals(df, n_vol, z_entrada, barras_excluidas_inicio, barras_excluidas_fin):
    ind = indicators(df, n_vol, z_entrada, barras_excluidas_inicio, barras_excluidas_fin)

    ret_norm = ind["ret_normalizado"]
    barra_num = ind["barra_num"]
    barras_restantes = ind["barras_restantes"]

    no_es_inicio = barra_num >= barras_excluidas_inicio
    no_es_final = barras_restantes >= barras_excluidas_fin

    entries = (ret_norm <= -z_entrada) & no_es_inicio & no_es_final
    entries = entries.fillna(False)

    reciclado = ret_norm >= 0
    ultima_barra_sesion = barras_restantes == 0

    exits = (reciclado | ultima_barra_sesion).fillna(False)
    exits = exits & ~entries

    return entries, exits