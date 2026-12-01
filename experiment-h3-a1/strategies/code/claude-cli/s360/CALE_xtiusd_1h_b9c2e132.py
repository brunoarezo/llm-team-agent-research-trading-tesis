import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_min": (12, 22, "int"),        # hora UTC de inicio de la ventana de cierre del viernes (también hora de referencia)
    "ventana_horas": (1, 6, "int"),     # ancho en horas de la ventana de entrada tras hora_min
    "caida_atr": (0.2, 2.5, "float"),   # caída mínima exigida, en múltiplos de ATR(14) horario
    "tendencia_bars": (24, 200, "int"), # ventana de la media móvil de tendencia estructural
    "hold_bars": (24, 96, "int"),       # barras horarias mantenidas tras la entrada (cubre reapertura del lunes)
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def indicators(df, hora_min, ventana_horas, caida_atr, tendencia_bars, hold_bars):
    hour = df.index.hour
    dow = df.index.dayofweek  # 4 = viernes
    date_key = df.index.normalize()

    hora_max = hora_min + ventana_horas

    # ATR(14) horario, causal (usa solo barras pasadas y la actual cerrada)
    tr = _true_range(df)
    atr = tr.rolling(14, min_periods=14).mean()

    # Media móvil de tendencia estructural
    sma_tendencia = df["close"].rolling(tendencia_bars, min_periods=tendencia_bars).mean()

    # Nivel de referencia: cierre de la barra del viernes en hora_min
    es_barra_ref = (dow == 4) & (hour == hora_min)
    ref_raw = df["close"].where(es_barra_ref)

    # Referencia intradía: solo rellena hacia adelante dentro del mismo día (para medir la caída del propio viernes)
    ref_intradia = ref_raw.groupby(date_key).transform(lambda s: s.ffill())

    # Referencia persistente: se arrastra hacia adelante a través del fin de semana (para la condición de recuperación)
    ref_persistente = ref_raw.ffill()

    caida_precio = ref_intradia - df["close"]
    umbral_caida = caida_atr * atr

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["sma_tendencia"] = sma_tendencia
    out["ref_intradia"] = ref_intradia
    out["ref_persistente"] = ref_persistente
    out["caida_precio"] = caida_precio
    out["umbral_caida"] = umbral_caida
    out["hora"] = hour
    out["dow"] = dow
    return out


def generate_signals(df, hora_min, ventana_horas, caida_atr, tendencia_bars, hold_bars):
    ind = indicators(df, hora_min, ventana_horas, caida_atr, tendencia_bars, hold_bars)

    hour = ind["hora"]
    dow = ind["dow"]
    hora_max = hora_min + ventana_horas

    en_ventana_viernes = (dow == 4) & (hour >= hora_min) & (hour < hora_max)
    caida_real = ind["ref_intradia"].notna() & (ind["caida_precio"] > ind["umbral_caida"])
    sobre_tendencia = df["close"] > ind["sma_tendencia"]

    entries = en_ventana_viernes & caida_real & sobre_tendencia
    entries = entries.fillna(False)

    # Salida por tiempo: exactamente hold_bars barras después de cada entrada (causal, sin fuga de futuro)
    salida_por_tiempo = entries.shift(hold_bars, fill_value=False)

    # Salida por recuperación: el cierre vuelve a superar el nivel de referencia del viernes
    salida_por_recuperacion = (df["close"] > ind["ref_persistente"]).fillna(False)

    exits = (salida_por_tiempo | salida_por_recuperacion).astype(bool)

    entries = entries.reindex(df.index, fill_value=False).astype(bool)
    exits = exits.reindex(df.index, fill_value=False).astype(bool)

    return entries, exits