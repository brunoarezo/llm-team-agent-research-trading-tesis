import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (6, 10, "int"),
    "hora_salida": (10, 15, "int"),
    "hora_referencia": (0, 5, "int"),
    "umbral_ret": (-0.0050, 0.0010, "float"),
    "hold_bars": (2, 8, "int"),
}


def _session_return(df, hora_entrada, hora_referencia):
    """Retorno de la sesión asiática ya cerrada, calculado solo con barras
    anteriores a hora_entrada del mismo día. Sin usar datos futuros."""
    idx = df.index
    dias = idx.normalize()
    horas = idx.hour

    close = df["close"]

    # Cierre de la última barra ANTES de hora_entrada, del mismo día.
    pre_entrada_mask = horas < hora_entrada
    close_pre_entrada = close.where(pre_entrada_mask)
    ultimo_cierre_pre = close_pre_entrada.groupby(dias).ffill()

    # Cierre de la barra de hora_referencia (o la más cercana anterior a ella
    # dentro del mismo día), tomado también solo de barras ya cerradas.
    ref_mask = horas <= hora_referencia
    close_ref = close.where(ref_mask)
    cierre_referencia = close_ref.groupby(dias).ffill()

    ret_sesion = ultimo_cierre_pre - cierre_referencia
    return ret_sesion


def indicators(df, hora_entrada, hora_salida, hora_referencia, umbral_ret, hold_bars):
    idx = df.index
    ret_sesion = _session_return(df, hora_entrada, hora_referencia)

    out = pd.DataFrame(index=idx)
    out["dia_semana"] = idx.dayofweek  # 0=lunes, 1=martes, 2=miercoles
    out["hora"] = idx.hour
    out["ret_sesion_asiatica"] = ret_sesion
    out["es_entrada_dia"] = out["dia_semana"].isin([1, 2])
    out["es_hora_entrada"] = out["hora"] == hora_entrada
    out["es_hora_salida"] = out["hora"] == hora_salida
    return out


def generate_signals(df, hora_entrada, hora_salida, hora_referencia, umbral_ret, hold_bars):
    ind = indicators(df, hora_entrada, hora_salida, hora_referencia, umbral_ret, hold_bars)

    entries = (
        ind["es_entrada_dia"]
        & ind["es_hora_entrada"]
        & (ind["ret_sesion_asiatica"] < umbral_ret)
    )
    entries = entries.fillna(False)

    # Salida "natural": barra de hora_salida del mismo día en que se entró.
    dias = df.index.normalize()
    dia_entrada = pd.Series(np.where(entries, dias, pd.NaT), index=df.index)
    dia_entrada = dia_entrada.replace(0, np.nan)
    dia_entrada_ffill = pd.Series(dias.where(entries), index=df.index).ffill()

    salida_natural = ind["es_hora_salida"] & (dias == dia_entrada_ffill)

    # Fallback por barras: si hora_salida no aparece ese día (festivo/hueco),
    # se sale a las hold_bars barras tras la entrada.
    n = len(df)
    exits = pd.Series(False, index=df.index)
    entry_positions = np.flatnonzero(entries.to_numpy())

    for pos in entry_positions:
        dia_de_entrada = dias[pos]
        limite = min(pos + hold_bars, n - 1)
        # Busca salida natural dentro de la ventana [pos+1, limite] del mismo día.
        ventana = range(pos + 1, limite + 1)
        salida_pos = None
        for j in ventana:
            if dias[j] != dia_de_entrada:
                break
            if ind["es_hora_salida"].iloc[j]:
                salida_pos = j
                break
        if salida_pos is None:
            salida_pos = limite
        exits.iloc[salida_pos] = True

    return entries, exits