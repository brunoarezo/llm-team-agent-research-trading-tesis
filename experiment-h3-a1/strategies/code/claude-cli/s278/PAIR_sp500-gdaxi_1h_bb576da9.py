import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (40, 300, "int"),
    "umbral_entrada": (1.2, 3.5, "float"),
    "umbral_salida": (0.1, 1.2, "float"),
    "hold_max": (12, 240, "int"),
    "gap_max_atr": (0.5, 4.0, "float"),
}


def _atr(df, periodo=24):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(periodo, min_periods=periodo).mean()


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max, gap_max_atr):
    idx = df_a.index.intersection(df_b.index)
    a = df_a.loc[idx]
    b = df_b.loc[idx]

    log_a = np.log(a["close"])
    log_b = np.log(b["close"])
    spread = log_a - log_b

    media = spread.rolling(ventana, min_periods=ventana).mean()
    desv = spread.rolling(ventana, min_periods=ventana).std(ddof=0)
    z = (spread - media) / desv.replace(0, np.nan)

    # Filtro de solapamiento horario amplio: ambos mercados deben tener
    # actividad real en la barra (volumen positivo en ambas patas).
    solapamiento = (a["volume"] > 0) & (b["volume"] > 0)

    atr_a = _atr(a, 24)
    atr_b = _atr(b, 24)

    gap_a = (a["open"] - a["close"].shift(1)).abs()
    gap_b = (b["open"] - b["close"].shift(1)).abs()

    gap_ok_a = gap_a <= (gap_max_atr * atr_a)
    gap_ok_b = gap_b <= (gap_max_atr * atr_b)
    sin_gap_excesivo = gap_ok_a & gap_ok_b

    out = pd.DataFrame(index=idx)
    out["log_a"] = log_a
    out["log_b"] = log_b
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["solapamiento"] = solapamiento
    out["atr_a"] = atr_a
    out["atr_b"] = atr_b
    out["gap_a"] = gap_a
    out["gap_b"] = gap_b
    out["sin_gap_excesivo"] = sin_gap_excesivo
    out["condicion_valida"] = solapamiento & sin_gap_excesivo & z.notna()

    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max, gap_max_atr):
    ind = indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max, gap_max_atr)

    z = ind["z"]
    valido = ind["condicion_valida"]

    entradas_largo = pd.Series(False, index=ind.index)
    salidas_largo = pd.Series(False, index=ind.index)
    entradas_corto = pd.Series(False, index=ind.index)
    salidas_corto = pd.Series(False, index=ind.index)

    en_posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    z_vals = z.to_numpy()
    valido_vals = valido.to_numpy()

    for i in range(len(ind)):
        z_i = z_vals[i]
        valido_i = valido_vals[i]

        if en_posicion == 0:
            if valido_i and not np.isnan(z_i):
                if z_i < -umbral_entrada:
                    entradas_largo.iloc[i] = True
                    en_posicion = 1
                    barras_en_posicion = 0
                elif z_i > umbral_entrada:
                    entradas_corto.iloc[i] = True
                    en_posicion = -1
                    barras_en_posicion = 0
        else:
            barras_en_posicion += 1
            salir_por_reversion = (not np.isnan(z_i)) and (abs(z_i) < umbral_salida)
            salir_por_tiempo = barras_en_posicion >= hold_max

            if en_posicion == 1 and (salir_por_reversion or salir_por_tiempo):
                salidas_largo.iloc[i] = True
                en_posicion = 0
                barras_en_posicion = 0
            elif en_posicion == -1 and (salir_por_reversion or salir_por_tiempo):
                salidas_corto.iloc[i] = True
                en_posicion = 0
                barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto