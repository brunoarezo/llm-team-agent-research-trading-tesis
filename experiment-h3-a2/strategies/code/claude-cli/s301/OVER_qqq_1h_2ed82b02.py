import pandas as pd
import numpy as np

PARAM_SPACE = {
    "umbral_k": (0.2, 2.0, "float"),      # umbrales de debilidad intradía, en múltiplos de ATR%
    "k_vol": (1.0, 3.0, "float"),         # tope de régimen: ATR corto vs ATR largo
    "atr_n": (5, 30, "int"),              # sesiones para el ATR corto
    "atr_largo": (30, 120, "int"),        # sesiones para el ATR largo (referencia de régimen)
    "n_tendencia": (20, 100, "int"),      # sesiones para la media de tendencia
}

# Estructura fija de la sesión regular (no es un parámetro libre: es la
# geometría del calendario, igual para todos los valores de PARAM_SPACE).
_BARS_PER_SESSION = 7
_PENULT_BAR = _BARS_PER_SESSION - 2  # índice 5 (0-based): penúltima barra
_LAST_BAR = _BARS_PER_SESSION - 1    # índice 6 (0-based): última barra
_FIRST_BAR = 0                       # primera barra de la sesión siguiente


def _session_frame(df, atr_n, atr_largo, n_tendencia):
    """Construye todos los valores continuos, sin usar datos futuros.

    Todo lo que depende de la sesión "actual" (retorno hasta la barra, número
    de barra dentro de la sesión) se calcula solo con barras ya cerradas de
    esa misma sesión (groupby().cumcount() / transform('first') son
    estrictamente hacia atrás en el tiempo).

    Todo lo que depende de sesiones completas (ATR diario, media de cierres)
    se calcula sobre un dataframe diario agregado y luego se desplaza UNA
    sesión (shift(1)) antes de proyectarlo sobre las barras intradía: así,
    durante la sesión en curso solo se usa información de sesiones ya
    cerradas, nunca de la sesión que todavía se está formando.
    """
    session_date = pd.Series(df.index.date, index=df.index)
    grp = df.groupby(session_date, sort=False)

    # Posición dentro de la sesión (0-based). cumcount() solo mira filas
    # anteriores del mismo grupo: es causal por construcción.
    bar_num = grp.cumcount()

    # Precio de apertura de la sesión: el primer valor del grupo siempre es
    # cronológicamente anterior o igual a la fila actual -> causal.
    session_open = grp["open"].transform("first")
    session_return = df["close"] / session_open - 1.0

    # --- Agregado diario (una fila por sesión) ---
    daily = df.groupby(session_date, sort=True).agg(
        d_open=("open", "first"),
        d_high=("high", "max"),
        d_low=("low", "min"),
        d_close=("close", "last"),
    )

    prev_close = daily["d_close"].shift(1)
    tr = pd.concat(
        [
            daily["d_high"] - daily["d_low"],
            (daily["d_high"] - prev_close).abs(),
            (daily["d_low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr_short_daily = tr.rolling(atr_n, min_periods=atr_n).mean()
    atr_long_daily = tr.rolling(atr_largo, min_periods=atr_largo).mean()
    sma_close_daily = daily["d_close"].rolling(n_tendencia, min_periods=n_tendencia).mean()

    # Desplazamos una sesión completa: lo que se usa durante la sesión en
    # curso es siempre "tal como quedó al cierre de la sesión anterior".
    atr_short_lag = atr_short_daily.shift(1)
    atr_long_lag = atr_long_daily.shift(1)
    sma_close_lag = sma_close_daily.shift(1)
    prev_session_close_lag = daily["d_close"].shift(1)

    # Proyectamos los valores diarios (ya desplazados) sobre cada barra
    # intradía de la sesión correspondiente.
    atr_short = session_date.map(atr_short_lag)
    atr_long = session_date.map(atr_long_lag)
    sma_close = session_date.map(sma_close_lag)
    prev_session_close = session_date.map(prev_session_close_lag)

    atr_short_pct = atr_short / prev_session_close.replace(0.0, np.nan)
    vol_ratio = atr_short / atr_long.replace(0.0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["bar_num"] = bar_num
    out["session_return"] = session_return
    out["atr_short_pct"] = atr_short_pct
    out["atr_long"] = atr_long
    out["atr_short"] = atr_short
    out["vol_ratio"] = vol_ratio
    out["sma_close"] = sma_close
    out["prev_session_close"] = prev_session_close
    return out


def indicators(df, umbral_k, k_vol, atr_n, atr_largo, n_tendencia):
    feats = _session_frame(df, atr_n, atr_largo, n_tendencia)

    weakness_threshold = umbral_k * feats["atr_short_pct"]
    regime_ratio = feats["vol_ratio"]
    trend_gap = feats["prev_session_close"] - feats["sma_close"]

    out = feats.copy()
    out["weakness_threshold"] = weakness_threshold
    out["regime_ratio"] = regime_ratio
    out["regime_limit"] = k_vol
    out["trend_gap"] = trend_gap
    return out


def generate_signals(df, umbral_k, k_vol, atr_n, atr_largo, n_tendencia):
    feats = _session_frame(df, atr_n, atr_largo, n_tendencia)

    weak = feats["session_return"] < -(umbral_k * feats["atr_short_pct"])
    regime_ok = feats["vol_ratio"] <= k_vol
    trend_ok = feats["prev_session_close"] > feats["sma_close"]

    condition = (weak & regime_ok & trend_ok).fillna(False)

    # La condición se evalúa al cierre de la penúltima barra de la sesión
    # (barra ya cerrada). Se dispara la entrada en la barra siguiente
    # (última barra de la sesión), usando shift(1): valor de la fila
    # anterior, puramente causal.
    armed_at_penult = condition & (feats["bar_num"] == _PENULT_BAR)
    entries = armed_at_penult.shift(1).fillna(False).astype(bool)
    entries &= feats["bar_num"] == _LAST_BAR

    # Salida en la apertura de la primera barra de la sesión siguiente:
    # se cierra cualquier posición abierta al llegar a la primera barra de
    # cada sesión (información propia de la fila actual, causal).
    exits = (feats["bar_num"] == _FIRST_BAR).fillna(False).astype(bool)

    entries = entries.reindex(df.index, fill_value=False).astype(bool)
    exits = exits.reindex(df.index, fill_value=False).astype(bool)
    return entries, exits