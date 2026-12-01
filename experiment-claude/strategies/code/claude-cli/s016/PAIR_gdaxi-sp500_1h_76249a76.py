import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (100, 800, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "barras_max": (4, 24, "int"),
}


def _preparar_base(df_a, df_b, ventana):
    """Calcula el spread log(a)-log(b), su z-score con ventana larga L y
    los retornos log de cada pata. Todo se apoya en rolling con
    min_periods=ventana, así los primeros `ventana` valores son NaN
    (sin datos futuros, sin estadísticos sobre la serie completa)."""
    close_a = df_a["close"]
    close_b = df_b["close"]

    ret_a = np.log(close_a / close_a.shift(1))
    ret_b = np.log(close_b / close_b.shift(1))

    spread = np.log(close_a) - np.log(close_b)
    media_L = spread.rolling(ventana, min_periods=ventana).mean()
    desv_L = spread.rolling(ventana, min_periods=ventana).std()
    desv_L = desv_L.replace(0.0, np.nan)

    z = (spread - media_L) / desv_L

    # Barra de reapertura europea = primera barra de un nuevo día de
    # negociación en el índice de tiempo compartido por ambos marcos.
    dias = pd.Series(df_a.index, index=df_a.index)
    dias = dias.map(lambda ts: ts.date() if hasattr(ts, "date") else ts)
    primera_barra_dia = (dias != dias.shift(1))

    # Diferencial de la última barra europea del día previo: como la
    # barra de reapertura es la primera del día, la barra inmediatamente
    # anterior (shift(1), sin mirar al futuro) es el cierre de subasta.
    diff_cierre = ret_a.shift(1) - ret_b.shift(1)

    return spread, media_L, desv_L, z, ret_a, ret_b, primera_barra_dia, diff_cierre


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, barras_max):
    (spread, media_L, desv_L, z, ret_a, ret_b,
     primera_barra_dia, diff_cierre) = _preparar_base(df_a, df_b, ventana)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media_L"] = media_L
    out["desviacion_L"] = desv_L
    out["z"] = z
    out["retorno_a"] = ret_a
    out["retorno_b"] = ret_b
    out["primera_barra_dia"] = primera_barra_dia.astype(bool)
    out["diferencial_cierre_subasta"] = diff_cierre
    out["umbral_entrada"] = umbral_entrada
    out["umbral_salida"] = umbral_salida
    out["barras_max"] = barras_max
    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, barras_max):
    (spread, media_L, desv_L, z, ret_a, ret_b,
     primera_barra_dia, diff_cierre) = _preparar_base(df_a, df_b, ventana)

    # --- Entradas: solo en la barra de reapertura europea, con el
    # z-score fuera de banda y el desalineamiento de la subasta previa
    # apuntando en el sentido consistente con la reversión esperada. ---
    cond_barato = primera_barra_dia & (z < -umbral_entrada) & (diff_cierre < 0)
    cond_caro = primera_barra_dia & (z > umbral_entrada) & (diff_cierre > 0)

    entradas_largo = cond_barato.fillna(False).astype(bool)
    entradas_corto = cond_caro.fillna(False).astype(bool)

    # --- Salidas: reversión de z hacia el centro, o tiempo máximo en
    # barras desde la última entrada de cada lado (lo que ocurra antes). ---
    z_abs = z.abs()
    salida_por_z = (z_abs < umbral_salida).fillna(False)

    pos = pd.Series(np.arange(len(df_a), dtype=float), index=df_a.index)

    ultima_entrada_largo = pos.where(entradas_largo).ffill()
    barras_desde_largo = pos - ultima_entrada_largo
    salida_tiempo_largo = (barras_desde_largo >= barras_max).fillna(False)

    ultima_entrada_corto = pos.where(entradas_corto).ffill()
    barras_desde_corto = pos - ultima_entrada_corto
    salida_tiempo_corto = (barras_desde_corto >= barras_max).fillna(False)

    salidas_largo = (salida_por_z | salida_tiempo_largo).fillna(False).astype(bool)
    salidas_corto = (salida_por_z | salida_tiempo_corto).fillna(False).astype(bool)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto