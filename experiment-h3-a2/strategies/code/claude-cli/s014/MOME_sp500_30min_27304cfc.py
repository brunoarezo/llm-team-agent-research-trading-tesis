import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_periodo": (5, 30, "int"),
    "umbral_k": (0.2, 3.0, "float"),
    "horas_entrada": (0.5, 3.5, "float"),
    "n_barras_ancla": (1, 6, "int"),
}


def _minutos_del_dia(index):
    # Minutos transcurridos desde medianoche para cada barra (hora de INICIO de la barra).
    return index.hour * 60 + index.minute


def indicators(df, atr_periodo, umbral_k, horas_entrada, n_barras_ancla):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    idx = df.index

    minutos = pd.Series(_minutos_del_dia(idx), index=idx)
    dia = pd.Series(idx.normalize(), index=idx)

    apertura_min = 9 * 60 + 30   # 09:30 apertura de contado NY
    cierre_min = 16 * 60         # 16:00 cierre de contado NY

    # Etiqueta (inicio de barra) de la barra ancla: la n_barras_ancla-esima barra tras la apertura.
    ancla_label = apertura_min + (n_barras_ancla - 1) * 30
    # Etiqueta de la barra cuyo CIERRE ocurre "horas_entrada" horas antes del cierre de contado.
    entrada_label = round((cierre_min - horas_entrada * 60 - 30) / 30.0) * 30
    # Etiqueta de la ultima barra de la sesion (cierra justo en el cierre de contado).
    ultima_label = cierre_min - 30

    es_barra_ancla = minutos == ancla_label
    ancla_cruda = close.where(es_barra_ancla)
    # Forward-fill solo hacia adelante en el tiempo, dentro de cada sesion: 100% causal.
    ancla = ancla_cruda.groupby(dia).ffill()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_periodo).mean()

    r_tarde = close / ancla - 1.0
    umbral_dinamico = umbral_k * (atr / close)

    es_barra_entrada = (minutos == entrada_label).astype(float)
    es_ultima_barra = (minutos == ultima_label).astype(float)

    out = pd.DataFrame(index=idx)
    out["ancla"] = ancla
    out["atr"] = atr
    out["r_tarde"] = r_tarde
    out["umbral_dinamico"] = umbral_dinamico
    out["es_barra_entrada"] = es_barra_entrada
    out["es_ultima_barra"] = es_ultima_barra
    return out


def generate_signals(df, atr_periodo, umbral_k, horas_entrada, n_barras_ancla):
    ind = indicators(df, atr_periodo, umbral_k, horas_entrada, n_barras_ancla)
    close = df["close"]

    deriva_alcista = ind["r_tarde"] > ind["umbral_dinamico"]
    datos_validos = ind["ancla"].notna() & ind["atr"].notna()

    entries = (ind["es_barra_entrada"] > 0.5) & deriva_alcista & datos_validos
    exits = (close < ind["ancla"]) | (ind["es_ultima_barra"] > 0.5)

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)
    return entries, exits