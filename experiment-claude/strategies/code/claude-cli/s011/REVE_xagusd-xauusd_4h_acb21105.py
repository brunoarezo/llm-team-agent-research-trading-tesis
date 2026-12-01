import pandas as pd
import numpy as np

PARAM_SPACE = {
    "k_barras": (3, 20, "int"),
    "atr_periodo": (5, 30, "int"),
    "ventana_percentil": (40, 250, "int"),
    "umbral_percentil": (0.80, 0.98, "float"),
    "h_barras": (3, 30, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    a = df["high"] - df["low"]
    b = (df["high"] - prev_close).abs()
    c = (df["low"] - prev_close).abs()
    return pd.concat([a, b, c], axis=1).max(axis=1)


def _retorno_normalizado(df, k_barras, atr_periodo):
    log_ret_k = np.log(df["close"] / df["close"].shift(k_barras))
    tr = _true_range(df)
    atr = tr.rolling(atr_periodo, min_periods=atr_periodo).mean()
    atr_norm = atr / df["close"]
    return log_ret_k / atr_norm.replace(0, np.nan)


def indicators(df_a, df_b, k_barras, atr_periodo, ventana_percentil, umbral_percentil, h_barras):
    idx = df_a.index.intersection(df_b.index)
    df_a = df_a.loc[idx]
    df_b = df_b.loc[idx]

    ret_norm_a = _retorno_normalizado(df_a, k_barras, atr_periodo)
    ret_norm_b = _retorno_normalizado(df_b, k_barras, atr_periodo)

    diferencial = ret_norm_a - ret_norm_b

    diferencial_abs = diferencial.abs()
    umbral_dinamico = diferencial_abs.rolling(
        ventana_percentil, min_periods=ventana_percentil
    ).quantile(umbral_percentil)

    out = pd.DataFrame(index=idx)
    out["ret_norm_a"] = ret_norm_a
    out["ret_norm_b"] = ret_norm_b
    out["diferencial"] = diferencial
    out["umbral_dinamico"] = umbral_dinamico
    return out


def generate_signals(df_a, df_b, k_barras, atr_periodo, ventana_percentil, umbral_percentil, h_barras):
    ind = indicators(df_a, df_b, k_barras, atr_periodo, ventana_percentil, umbral_percentil, h_barras)
    idx = ind.index

    diferencial = ind["diferencial"]
    umbral = ind["umbral_dinamico"]

    validos = diferencial.notna() & umbral.notna()

    # Diferencial = ret_norm_a - ret_norm_b (A = xagusd, B = xauusd).
    # Spread barato (plata se ha descolgado a la baja frente al oro) -> diferencial muy negativo
    # -> largo el spread (comprar A=plata, vender B=oro), esperando reversión al alza del diferencial.
    entradas_largo_raw = validos & (diferencial < -umbral)
    # Diferencial muy positivo -> plata se ha disparado frente al oro -> corto el spread.
    entradas_corto_raw = validos & (diferencial > umbral)

    n = len(idx)
    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    diferencial_vals = diferencial.values
    entradas_largo_vals = entradas_largo_raw.values
    entradas_corto_vals = entradas_corto_raw.values

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0
    signo_entrada = 0

    for i in range(n):
        d = diferencial_vals[i]
        d_valido = not np.isnan(d) if d is not None else False

        if posicion == 0:
            if entradas_largo_vals[i]:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_posicion = 0
                signo_entrada = -1  # entró estando el diferencial negativo
            elif entradas_corto_vals[i]:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_posicion = 0
                signo_entrada = 1  # entró estando el diferencial positivo
        else:
            barras_en_posicion += 1
            salir = False

            if d_valido:
                cambio_signo = (signo_entrada == -1 and d >= 0) or (signo_entrada == 1 and d <= 0)
                if cambio_signo:
                    salir = True

            if barras_en_posicion >= h_barras:
                salir = True

            if salir:
                if posicion == 1:
                    salidas_largo.iloc[i] = True
                else:
                    salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0
                signo_entrada = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto