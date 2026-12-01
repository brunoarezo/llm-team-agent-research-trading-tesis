import pandas as pd
import numpy as np

# Estrategia: reversion del spread audusd/nzdusd anclada a bandas de percentil
# de largo plazo (sin z-score), con confirmacion de "freno" del movimiento antes
# de entrar y salida por retorno a la mediana movil o por ruptura estructural
# del rango (stop).

PARAM_SPACE = {
    # ventana larga (en barras de 4h) sobre la que se calculan los percentiles;
    # >1 ano de barras de 4h son ~2190, centramos el rango por debajo de eso
    # para no forzar el optimo al extremo
    "n_ventana": (250, 1500, "int"),
    # percentil bajo que define "spread barato" (el alto es su espejo, 100-p_bajo)
    "p_bajo": (5.0, 25.0, "float"),
    # el percentil de stop se define como fraccion del percentil de entrada,
    # lo que garantiza p_stop < p_bajo siempre (banda de stop mas extrema)
    "frac_stop": (0.2, 0.8, "float"),
    # barras usadas para confirmar que el spread dejo de moverse en contra
    # antes de entrar
    "n_conf": (2, 10, "int"),
}


def indicators(df_a, df_b, n_ventana, p_bajo, frac_stop, n_conf):
    ratio = df_a["close"] / df_b["close"]
    S = ratio / ratio.iloc[0]

    p_stop = p_bajo * frac_stop

    q_low = S.rolling(window=n_ventana, min_periods=n_ventana).quantile(p_bajo / 100.0)
    q_high = S.rolling(window=n_ventana, min_periods=n_ventana).quantile(1.0 - p_bajo / 100.0)
    q_mid = S.rolling(window=n_ventana, min_periods=n_ventana).quantile(0.5)
    q_stop_low = S.rolling(window=n_ventana, min_periods=n_ventana).quantile(p_stop / 100.0)
    q_stop_high = S.rolling(window=n_ventana, min_periods=n_ventana).quantile(1.0 - p_stop / 100.0)

    # minimo/maximo de las n_conf barras ANTERIORES (excluye la barra actual)
    # para verificar que el valor actual ya no hace nuevos minimos/maximos
    min_prev = S.shift(1).rolling(window=n_conf, min_periods=n_conf).min()
    max_prev = S.shift(1).rolling(window=n_conf, min_periods=n_conf).max()

    confirm_long = S > min_prev
    confirm_short = S < max_prev

    out = pd.DataFrame(index=df_a.index)
    out["S"] = S
    out["q_low"] = q_low
    out["q_mid"] = q_mid
    out["q_high"] = q_high
    out["q_stop_low"] = q_stop_low
    out["q_stop_high"] = q_stop_high
    out["confirm_long"] = confirm_long
    out["confirm_short"] = confirm_short
    return out


def generate_signals(df_a, df_b, n_ventana, p_bajo, frac_stop, n_conf):
    ind = indicators(df_a, df_b, n_ventana, p_bajo, frac_stop, n_conf)

    S = ind["S"]
    q_low = ind["q_low"]
    q_mid = ind["q_mid"]
    q_high = ind["q_high"]
    q_stop_low = ind["q_stop_low"]
    q_stop_high = ind["q_stop_high"]
    confirm_long = ind["confirm_long"].fillna(False)
    confirm_short = ind["confirm_short"].fillna(False)

    valid = (
        q_low.notna()
        & q_mid.notna()
        & q_high.notna()
        & q_stop_low.notna()
        & q_stop_high.notna()
    )

    # entrada largo (spread barato): por debajo del percentil bajo pero
    # todavia dentro del rango (no roto el stop) y con confirmacion de rebote
    entradas_largo = valid & (S < q_low) & (S >= q_stop_low) & confirm_long

    # entrada corto (spread caro): espejo de la entrada larga
    entradas_corto = valid & (S > q_high) & (S <= q_stop_high) & confirm_short

    # salida largo: vuelve a la mediana (objetivo cumplido) o rompe el stop
    # por abajo (ruptura estructural, se abandona)
    salidas_largo = valid & ((S >= q_mid) | (S < q_stop_low))

    # salida corto: espejo de la salida larga
    salidas_corto = valid & ((S < q_mid) | (S > q_stop_high))

    entradas_largo = entradas_largo.fillna(False).astype(bool)
    salidas_largo = salidas_largo.fillna(False).astype(bool)
    entradas_corto = entradas_corto.fillna(False).astype(bool)
    salidas_corto = salidas_corto.fillna(False).astype(bool)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto