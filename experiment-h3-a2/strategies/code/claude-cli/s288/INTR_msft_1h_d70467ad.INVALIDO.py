import pandas as pd
import numpy as np

PARAM_SPACE = {
    "barra_entrada": (1, 6, "int"),
    "lookback_n": (1, 5, "int"),
    "atr_n": (5, 30, "int"),
    "sl_atr": (0.5, 4.0, "float"),
}


def _session_key(df):
    # Fecha de sesión (asume que el df ya viene filtrado a sesión regular)
    return pd.Series(df.index.date, index=df.index)


def indicators(df, barra_entrada, lookback_n, atr_n, sl_atr):
    session = _session_key(df)
    grp = session

    # Índice de barra dentro de la sesión (0 = apertura), causal (cumcount)
    session_bar_idx = df.groupby(grp).cumcount()

    # Mínimo de los cierres de las 'lookback_n' barras previas de la MISMA sesión,
    # excluyendo la barra actual (shift(1)) -> nunca compara una barra contra sí misma
    prev_close_min = (
        df.groupby(grp)["close"]
        .transform(lambda s: s.shift(1).rolling(lookback_n, min_periods=1).min())
    )

    # Máximo acumulado (causal) del high dentro de la sesión hasta la barra actual
    running_session_high = df.groupby(grp)["high"].cummax()

    # Valor de ese máximo justo en la barra de entrada, propagado hacia adelante
    # dentro de la sesión (solo usa información pasada, no hay fuga de futuro)
    entry_bar_high = running_session_high.where(session_bar_idx == barra_entrada)
    session_high_at_entry = entry_bar_high.groupby(grp).ffill()

    # ATR causal (Wilder simplificado con media móvil simple)
    prev_close_global = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close_global).abs(),
            (df["low"] - prev_close_global).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=1).mean()

    # Precio y ATR en el momento de la entrada, propagados dentro de la sesión
    entry_price_raw = df["close"].where(session_bar_idx == barra_entrada)
    entry_price = entry_price_raw.groupby(grp).ffill()

    entry_atr_raw = atr.where(session_bar_idx == barra_entrada)
    entry_atr = entry_atr_raw.groupby(grp).ffill()

    adverse_move = entry_price - df["close"]

    # Último índice de barra de cada sesión (para saber si es la barra de cierre)
    session_last_idx = session_bar_idx.groupby(grp).transform("max")

    out = pd.DataFrame(index=df.index)
    out["session_bar_idx"] = session_bar_idx
    out["prev_close_min"] = prev_close_min
    out["running_session_high"] = running_session_high
    out["session_high_at_entry"] = session_high_at_entry
    out["atr"] = atr
    out["entry_price"] = entry_price
    out["entry_atr"] = entry_atr
    out["adverse_move"] = adverse_move
    out["session_last_idx"] = session_last_idx
    return out


def generate_signals(df, barra_entrada, lookback_n, atr_n, sl_atr):
    ind = indicators(df, barra_entrada, lookback_n, atr_n, sl_atr)

    session = _session_key(df)
    session_bar_idx = ind["session_bar_idx"]

    # --- Entrada ---
    debilidad_media_sesion = (
        (session_bar_idx == barra_entrada)
        & (df["close"] < df["open"])
        & ind["prev_close_min"].notna()
        & (df["close"] < ind["prev_close_min"])
    )
    entries = debilidad_media_sesion.fillna(False)

    # --- Salida ---
    hay_posicion = ind["entry_price"].notna()

    recupera_maximo = hay_posicion & ind["session_high_at_entry"].notna() & (
        df["close"] >= ind["session_high_at_entry"]
    )

    stop_atr = hay_posicion & ind["entry_atr"].notna() & (
        ind["adverse_move"] > sl_atr * ind["entry_atr"]
    )

    cierre_sesion = session_bar_idx == ind["session_last_idx"]

    exits = (recupera_maximo | stop_atr | cierre_sesion).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits