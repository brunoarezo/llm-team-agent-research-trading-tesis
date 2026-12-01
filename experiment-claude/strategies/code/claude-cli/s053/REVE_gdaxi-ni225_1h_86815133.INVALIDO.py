import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana_vol": (80, 320, "int"),
    "ventana_z": (15, 105, "int"),
    "umbral_entrada": (0.4, 2.0, "float"),
    "umbral_salida": (0.05, 0.55, "float"),
    "umbral_stop": (1.0, 4.0, "float"),
}

_MAX_HOLD_BARS = 18
_HORA_APERTURA_VENTANA = 14
_HORA_CIERRE_VENTANA = 16


def _align(df_a, df_b):
    idx = df_a.index
    if not df_b.index.equals(idx):
        df_b = df_b.reindex(idx, method="ffill")
    return df_a, df_b, idx


def _z_score_evento(d_evento, ventana_z):
    d_compacto = d_evento.dropna()
    media = d_compacto.rolling(ventana_z, min_periods=ventana_z).mean()
    desv = d_compacto.rolling(ventana_z, min_periods=ventana_z).std()
    z_compacto = (d_compacto - media) / desv
    return z_compacto


def _construir_indicadores(df_a, df_b, ventana_vol, ventana_z):
    df_a, df_b, idx = _align(df_a, df_b)
    close_a = df_a["close"]
    close_b = df_b["close"]

    ret_a = np.log(close_a / close_a.shift(1))
    ret_b = np.log(close_b / close_b.shift(1))

    vol_a = ret_a.rolling(ventana_vol, min_periods=ventana_vol).std()
    vol_b = ret_b.rolling(ventana_vol, min_periods=ventana_vol).std()

    hora = idx.hour
    dia = idx.normalize()
    mask14 = hora == _HORA_APERTURA_VENTANA
    mask16 = hora == _HORA_CIERRE_VENTANA

    close_a_14 = close_a.where(mask14).groupby(dia).ffill()
    close_b_14 = close_b.where(mask14).groupby(dia).ffill()

    r_a = np.log(close_a / close_a_14).where(mask16)
    r_b = np.log(close_b / close_b_14).where(mask16)

    r_a_norm = r_a / vol_a.where(mask16)
    r_b_norm = r_b / vol_b.where(mask16)

    d_evento = r_a_norm - r_b_norm
    z_evento = _z_score_evento(d_evento, ventana_z)

    d_ffill = d_evento.reindex(idx).ffill()
    z_ffill = z_evento.reindex(idx).ffill()

    spread_level = np.log(close_a) - np.log(close_b)
    spread_ret = spread_level.diff()
    stop_std = spread_ret.rolling(ventana_vol, min_periods=ventana_vol).std()

    out = pd.DataFrame(index=idx)
    out["ret_a"] = ret_a
    out["ret_b"] = ret_b
    out["vol_a"] = vol_a
    out["vol_b"] = vol_b
    out["d_evento"] = d_evento
    out["d"] = d_ffill
    out["z_evento"] = z_evento.reindex(idx)
    out["z"] = z_ffill
    out["spread_level"] = spread_level
    out["spread_ret"] = spread_ret
    out["stop_std"] = stop_std
    out["mask16"] = mask16
    return out


def indicators(df_a, df_b, ventana_vol, ventana_z, umbral_entrada, umbral_salida, umbral_stop):
    ind = _construir_indicadores(df_a, df_b, ventana_vol, ventana_z)
    ind = ind.drop(columns=["mask16"])
    return ind


def generate_signals(df_a, df_b, ventana_vol, ventana_z, umbral_entrada, umbral_salida, umbral_stop):
    ind = _construir_indicadores(df_a, df_b, ventana_vol, ventana_z)
    idx = ind.index
    n = len(idx)

    z = ind["z_evento"].to_numpy()
    spread_level = ind["spread_level"].to_numpy()
    stop_std = ind["stop_std"].to_numpy()
    mask16 = ind["mask16"].to_numpy()

    entradas_largo_raw = mask16 & ~np.isnan(z) & (z < -umbral_entrada)
    entradas_corto_raw = mask16 & ~np.isnan(z) & (z > umbral_entrada)

    entradas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    z_ff = ind["z"].to_numpy()

    state = 0
    entry_i = -1
    entry_spread = np.nan

    for i in range(n):
        if state == 0:
            if entradas_largo_raw[i]:
                entradas_largo[i] = True
                state = 1
                entry_i = i
                entry_spread = spread_level[i]
            elif entradas_corto_raw[i]:
                entradas_corto[i] = True
                state = -1
                entry_i = i
                entry_spread = spread_level[i]
        else:
            bars_since = i - entry_i
            z_actual = z_ff[i]
            reversion = (not np.isnan(z_actual)) and (abs(z_actual) < umbral_salida)
            tiempo_agotado = bars_since >= _MAX_HOLD_BARS

            if state == 1:
                adverso = entry_spread - spread_level[i]
                std_i = stop_std[i]
                stop_regimen = (not np.isnan(std_i)) and (adverso > umbral_stop * std_i)
                if tiempo_agotado or reversion or stop_regimen:
                    salidas_largo[i] = True
                    state = 0
            else:
                adverso = spread_level[i] - entry_spread
                std_i = stop_std[i]
                stop_regimen = (not np.isnan(std_i)) and (adverso > umbral_stop * std_i)
                if tiempo_agotado or reversion or stop_regimen:
                    salidas_corto[i] = True
                    state = 0

    entradas_largo_s = pd.Series(entradas_largo, index=idx)
    entradas_corto_s = pd.Series(entradas_corto, index=idx)
    salidas_largo_s = pd.Series(salidas_largo, index=idx)
    salidas_corto_s = pd.Series(salidas_corto, index=idx)

    return entradas_largo_s, salidas_largo_s, entradas_corto_s, salidas_corto_s