import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.1, 1.5, "float"),
    "hold_bars": (2, 40, "int"),
    "hora_entrada": (12, 20, "int"),
}


def indicators(df_a, df_b, ventana, entry_z, exit_z, hold_bars, hora_entrada):
    # Nunca se muta df_a/df_b: todo se calcula en Series nuevas para evitar
    # el error "assignment destination is read-only" (columnas de pandas en
    # modo copy-on-write son de solo lectura si se intenta escribir sobre
    # los propios df_a/df_b).
    close_a = df_a["close"].astype(float)
    close_b = df_b["close"].astype(float)

    spread = np.log(close_a) - np.log(close_b)
    spread_mean = spread.rolling(window=ventana, min_periods=ventana).mean()
    spread_std = spread.rolling(window=ventana, min_periods=ventana).std()

    # Evita división por cero sin tocar el array original (crea una Serie nueva).
    spread_std_safe = spread_std.where(spread_std > 0.0, other=np.nan)
    zscore = (spread - spread_mean) / spread_std_safe

    is_friday = pd.Series(spread.index.dayofweek == 4, index=spread.index)
    is_entry_hour = pd.Series(spread.index.hour == hora_entrada, index=spread.index)

    out = pd.DataFrame(
        {
            "spread": spread,
            "spread_mean": spread_mean,
            "spread_std": spread_std,
            "zscore": zscore,
            "is_friday": is_friday,
            "is_entry_hour": is_entry_hour,
        },
        index=spread.index,
    )
    return out


def generate_signals(df_a, df_b, ventana, entry_z, exit_z, hold_bars, hora_entrada):
    ind = indicators(df_a, df_b, ventana, entry_z, exit_z, hold_bars, hora_entrada)

    z = ind["zscore"]
    valid = z.notna()
    entry_window = ind["is_friday"] & ind["is_entry_hour"]

    # Entradas: viernes, en la hora de fin de sesión europea, si el spread
    # se desvía de su media más de entry_z desviaciones típicas.
    # Barato (z muy negativo) -> largo el spread; caro (z muy positivo) -> corto.
    entradas_largo = valid & entry_window & (z < -entry_z)
    entradas_corto = valid & entry_window & (z > entry_z)

    # Ventana causal "seguimos dentro de una operación abierta hace <= hold_bars
    # barras": mira hacia atrás (rolling trailing), nunca hacia adelante.
    open_largo = (
        entradas_largo.rolling(window=hold_bars + 1, min_periods=1)
        .max()
        .fillna(0)
        .astype(bool)
    )
    open_corto = (
        entradas_corto.rolling(window=hold_bars + 1, min_periods=1)
        .max()
        .fillna(0)
        .astype(bool)
    )

    # Salida forzada en la barra de reapertura, hold_bars barras después de la
    # entrada. shift(hold_bars) con desplazamiento positivo solo usa datos
    # pasados (nunca información futura).
    salida_forzada_largo = entradas_largo.shift(hold_bars).fillna(False).astype(bool)
    salida_forzada_corto = entradas_corto.shift(hold_bars).fillna(False).astype(bool)

    # Salida anticipada: el spread ya revirtió dentro de la banda de exit_z
    # mientras la operación seguía abierta.
    salida_anticipada_largo = valid & open_largo & (z.abs() < exit_z)
    salida_anticipada_corto = valid & open_corto & (z.abs() < exit_z)

    # Se excluye la propia barra de entrada para que entrada y salida del
    # mismo lado nunca coincidan en la misma barra.
    salidas_largo = (salida_forzada_largo | salida_anticipada_largo) & ~entradas_largo
    salidas_corto = (salida_forzada_corto | salida_anticipada_corto) & ~entradas_corto

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto