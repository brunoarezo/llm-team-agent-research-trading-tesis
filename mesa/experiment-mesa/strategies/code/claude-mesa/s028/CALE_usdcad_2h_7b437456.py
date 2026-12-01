import pandas as pd
import numpy as np

PARAM_SPACE = {
    "desplazamiento_min": (0.2, 1.4, "float"),
    "ventana_sesion": (2, 7, "int"),
    "tenencia": (4, 14, "int"),
}


def _atr(df, periodo=20):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low).abs(),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(periodo, min_periods=periodo).mean()


def indicators(df, desplazamiento_min, ventana_sesion, tenencia):
    close = df["close"]
    atr20 = _atr(df, 20)
    close_ref = close.shift(ventana_sesion)
    descuento = close - close_ref
    umbral = -desplazamiento_min * atr20

    out = pd.DataFrame(index=df.index)
    out["atr20"] = atr20
    out["close_ref"] = close_ref
    out["descuento"] = descuento
    out["umbral"] = umbral
    out["condicion_entrada"] = descuento <= umbral
    return out


def generate_signals(df, desplazamiento_min, ventana_sesion, tenencia):
    close = df["close"]
    n = len(df)
    atr20 = _atr(df, 20)
    close_ref = close.shift(ventana_sesion)
    descuento = close - close_ref
    umbral = -desplazamiento_min * atr20

    condicion_entrada = (descuento <= umbral) & atr20.notna() & close_ref.notna()

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close_vals = close.to_numpy()
    cond_vals = condicion_entrada.to_numpy()

    en_posicion = False
    barra_entrada = -1
    nivel_congelado = np.nan

    for i in range(n):
        if not en_posicion:
            if cond_vals[i]:
                entries.iat[i] = True
                en_posicion = True
                barra_entrada = i
                nivel_congelado = close_vals[barra_entrada - ventana_sesion] if barra_entrada - ventana_sesion >= 0 else np.nan
        else:
            barras_transcurridas = i - barra_entrada
            salida_por_tenencia = barras_transcurridas >= tenencia
            salida_por_recuperacion = (
                not np.isnan(nivel_congelado) and close_vals[i] > nivel_congelado
            )
            if salida_por_tenencia or salida_por_recuperacion:
                exits.iat[i] = True
                en_posicion = False
                barra_entrada = -1
                nivel_congelado = np.nan

    return entries, exits