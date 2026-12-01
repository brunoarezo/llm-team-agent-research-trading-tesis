import numpy as np
import pandas as pd

# --- Parámetros estructurales fijos (no optimizables: son horarios de sesión
# y ventanas de mercado, no perillas de ajuste) ---
NY_CLOSE_HOUR = 21     # hora UTC aproximada del cierre de Nueva York
EU_OPEN_HOUR = 7       # hora UTC aproximada de la apertura de Londres/Europa
ENTRY_WINDOW = 3       # nº de barras horarias tras la apertura europea válidas para entrar
BASELINE_WINDOW = 240  # ~10 días de barras horarias, referencia de volumen "normal"
ATR_WINDOW = 20        # ATR horario, fijo según la idea

PARAM_SPACE = {
    "disloc_mult": (0.3, 2.5, "float"),   # tamaño mínimo del desplazamiento nocturno, en ATR(20)
    "thin_mult": (0.3, 1.3, "float"),     # umbral de volumen "delgado" vs. volumen normal
    "trend_n": (10, 100, "int"),          # periodo de la SMA de estructura de medio plazo
    "hold_bars": (2, 12, "int"),          # barras máximas en posición
    "stop_mult": (0.5, 3.0, "float"),     # distancia del stop, en ATR(20)
}


def _atr20(df):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(ATR_WINDOW, min_periods=ATR_WINDOW).mean()


def _core(df, trend_n):
    hour = pd.Series(df.index.hour, index=df.index)

    atr20 = _atr20(df)
    atr20_safe = atr20.replace(0.0, np.nan)

    sma_trend = df["close"].rolling(trend_n, min_periods=trend_n).mean()

    # Cierre de referencia de Nueva York: valor de close en la barra de la
    # hora de cierre NY, propagado hacia adelante solo con valores pasados.
    ny_close_only = df["close"].where(hour == NY_CLOSE_HOUR)
    ny_ref_close = ny_close_only.ffill()

    # Desplazamiento nocturno acumulado, medido en unidades de ATR(20).
    disloc_atr = (df["close"] - ny_ref_close) / atr20_safe

    # Sesión nocturna: desde el cierre de NY hasta antes de la apertura europea.
    night_mask = (hour >= NY_CLOSE_HOUR) | (hour < EU_OPEN_HOUR)

    # Identificador de sesión nocturna: se incrementa en cada cierre de NY.
    session_id = (hour == NY_CLOSE_HOUR).cumsum()

    night_vol = df["volume"].where(night_mask, 0.0)
    sum_in_session = night_vol.groupby(session_id).cumsum()
    count_in_session = night_mask.astype(int).groupby(session_id).cumsum()
    recent_night_vol = sum_in_session / count_in_session.replace(0, np.nan)

    # Volumen "normal" de referencia: media móvil larga de volumen crudo,
    # excluyendo la barra actual (solo pasado).
    baseline_vol = (
        df["volume"].shift(1).rolling(BASELINE_WINDOW, min_periods=BASELINE_WINDOW // 4).mean()
    )
    baseline_vol_safe = baseline_vol.replace(0.0, np.nan)

    vol_ratio = recent_night_vol / baseline_vol_safe

    eu_window = ((hour >= EU_OPEN_HOUR) & (hour < EU_OPEN_HOUR + ENTRY_WINDOW)).astype(int)

    return {
        "hour": hour,
        "atr20": atr20,
        "sma_trend": sma_trend,
        "ny_ref_close": ny_ref_close,
        "disloc_atr": disloc_atr,
        "recent_night_vol": recent_night_vol,
        "baseline_vol": baseline_vol,
        "vol_ratio": vol_ratio,
        "eu_window": eu_window,
        "session_id": session_id,
        "count_in_session": count_in_session,
    }


def indicators(df, disloc_mult, thin_mult, trend_n, hold_bars, stop_mult):
    c = _core(df, trend_n)

    out = pd.DataFrame(index=df.index)
    out["hour"] = c["hour"]
    out["atr20"] = c["atr20"]
    out["sma_trend"] = c["sma_trend"]
    out["ny_ref_close"] = c["ny_ref_close"]
    out["disloc_atr"] = c["disloc_atr"]
    out["disloc_threshold"] = -float(disloc_mult)
    out["recent_night_vol"] = c["recent_night_vol"]
    out["baseline_vol"] = c["baseline_vol"]
    out["vol_ratio"] = c["vol_ratio"]
    out["thin_threshold"] = float(thin_mult)
    out["eu_window"] = c["eu_window"]
    # Nivel hipotético de stop si se entrara en esta barra (transparencia,
    # no se usa como señal aquí, se usa dinámicamente en generate_signals).
    out["hypothetical_stop_level"] = df["low"] - float(stop_mult) * c["atr20"]
    out["hold_bars_param"] = float(hold_bars)
    return out


def generate_signals(df, disloc_mult, thin_mult, trend_n, hold_bars, stop_mult):
    c = _core(df, trend_n)

    close = df["close"].to_numpy()
    low = df["low"].to_numpy()
    atr20 = c["atr20"].to_numpy()
    sma_trend = c["sma_trend"].to_numpy()
    ny_ref_close = c["ny_ref_close"].to_numpy()
    disloc_atr = c["disloc_atr"].to_numpy()
    vol_ratio = c["vol_ratio"].to_numpy()
    eu_window = c["eu_window"].to_numpy().astype(bool)
    count_in_session = c["count_in_session"].to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    valid = (
        eu_window
        & (count_in_session >= 1)
        & ~np.isnan(atr20)
        & ~np.isnan(sma_trend)
        & ~np.isnan(ny_ref_close)
        & ~np.isnan(disloc_atr)
        & ~np.isnan(vol_ratio)
    )

    cond_disloc = disloc_atr < -float(disloc_mult)          # desplazamiento bajista significativo
    cond_thin = vol_ratio < float(thin_mult)                # actividad nocturna por debajo de lo normal
    cond_trend = close > sma_trend                          # estructura de medio plazo alcista

    raw_entries = valid & cond_disloc & cond_thin & cond_trend

    # Simulación causal de una sola posición abierta a la vez: cada barra
    # solo usa información de la barra actual y de las anteriores.
    in_position = False
    entry_low = np.nan
    entry_atr = np.nan
    entry_ny_ref = np.nan
    bars_held = 0

    for t in range(n):
        if not in_position:
            if raw_entries[t]:
                entries[t] = True
                in_position = True
                entry_low = low[t]
                entry_atr = atr20[t]
                entry_ny_ref = ny_ref_close[t]
                bars_held = 0
        else:
            bars_held += 1
            hit_time = bars_held >= int(hold_bars)
            hit_target = close[t] >= entry_ny_ref
            hit_stop = close[t] < (entry_low - float(stop_mult) * entry_atr)
            if hit_time or hit_target or hit_stop:
                exits[t] = True
                in_position = False
                entry_low = np.nan
                entry_atr = np.nan
                entry_ny_ref = np.nan
                bars_held = 0

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s