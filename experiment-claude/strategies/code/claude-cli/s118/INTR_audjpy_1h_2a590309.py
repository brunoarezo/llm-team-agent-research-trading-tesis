import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Estrategia: arrastre del sesgo de riesgo de la sesión de Tokio hacia
# la apertura europea en AUD/JPY (1h).
#
# Definiciones (todas construidas SOLO con barras ya cerradas):
#   - "cierre de inicio de Asia": close de la barra cuya hora == hora_ini_asia,
#     propagado (ffill) hacia adelante dentro del mismo día calendario.
#   - "cierre pre-entrada": close de la barra cuya hora == hora_entrada-1
#     (última barra cerrada antes de la apertura europea), propagado (ffill)
#     hacia adelante dentro del mismo día.
#   - "mínimo de la sesión asiática": mínimo acumulado (cummin) de `low`
#     restringido a las horas [hora_ini_asia, hora_entrada-1] de cada día,
#     propagado (ffill) hacia adelante dentro del día.
#   - ATR clásico de atr_n barras, tomado también en la barra pre-entrada y
#     propagado igual que los cierres.
#
# Todas las propagaciones usan ffill/cummin, que solo miran hacia atrás en
# el índice temporal: nunca se usa información de una barra futura.
# ---------------------------------------------------------------------------

PARAM_SPACE = {
    "hora_ini_asia": (0, 5, "int"),    # hora (misma tz que el índice) de inicio de la sesión de Tokio
    "hora_entrada": (7, 13, "int"),    # hora de apertura europea / entrada
    "umbral_ret": (0.05, 1.5, "float"),  # múltiplo del ATR que debe superar el retorno asiático
    "atr_n": (5, 30, "int"),           # ventana del ATR
    "hold_bars": (2, 12, "int"),       # barras de 1h que dura el tramo europeo
}


def _session_features(df, hora_ini_asia, hora_entrada, atr_n):
    """Construye, sin usar información futura, las series continuas
    necesarias tanto para indicators() como para generate_signals()."""
    idx = df.index
    hour = idx.hour
    day = idx.floor("D")

    pre_entry_hour = (hora_entrada - 1) % 24

    close = df["close"]
    high = df["high"]
    low = df["low"]

    # --- cierre al inicio de la sesión asiática, propagado dentro del día ---
    asia_start_close_raw = close.where(hour == hora_ini_asia)
    asia_start_close = asia_start_close_raw.groupby(day).ffill()

    # --- cierre de la última barra cerrada antes de la entrada ---
    pre_entry_close_raw = close.where(hour == pre_entry_hour)
    pre_entry_close = pre_entry_close_raw.groupby(day).ffill()

    # --- retorno acumulado de la sesión asiática (en unidades de precio) ---
    ret_asia = pre_entry_close - asia_start_close

    # --- mínimo de la sesión asiática (desde hora_ini_asia hasta pre_entry_hour) ---
    in_session = (hour >= hora_ini_asia) & (hour <= pre_entry_hour)
    low_masked = low.where(in_session)
    session_low_running = low_masked.groupby(day).cummin()
    asian_session_low = session_low_running.groupby(day).ffill()

    # --- ATR clásico, tomado en la barra pre-entrada y propagado ---
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr_raw = tr.rolling(atr_n, min_periods=atr_n).mean()
    atr_at_pre_entry = atr_raw.where(hour == pre_entry_hour)
    atr = atr_at_pre_entry.groupby(day).ffill()

    return {
        "hour": pd.Series(hour, index=idx),
        "asia_start_close": asia_start_close,
        "pre_entry_close": pre_entry_close,
        "ret_asia": ret_asia,
        "asian_session_low": asian_session_low,
        "atr": atr,
    }


def indicators(df, hora_ini_asia, hora_entrada, umbral_ret, atr_n, hold_bars):
    feats = _session_features(df, hora_ini_asia, hora_entrada, atr_n)

    out = pd.DataFrame(index=df.index)
    out["asia_start_close"] = feats["asia_start_close"]
    out["pre_entry_close"] = feats["pre_entry_close"]
    out["ret_asia"] = feats["ret_asia"]
    out["atr"] = feats["atr"]
    out["asian_session_low"] = feats["asian_session_low"]
    out["umbral_atr"] = umbral_ret * feats["atr"]
    return out


def generate_signals(df, hora_ini_asia, hora_entrada, umbral_ret, atr_n, hold_bars):
    feats = _session_features(df, hora_ini_asia, hora_entrada, atr_n)
    hour = feats["hour"]

    ret_asia = feats["ret_asia"]
    atr = feats["atr"]
    asian_low = feats["asian_session_low"]

    is_entry_hour = hour.eq(hora_entrada)
    valid = ret_asia.notna() & atr.notna()

    entries = (
        is_entry_hour
        & valid
        & (ret_asia > 0)
        & (ret_asia > umbral_ret * atr)
    ).fillna(False)

    n = len(df)
    idx_arr = np.arange(n)

    # posición (en barras) de la última entrada, propagada hacia adelante
    entry_pos_raw = pd.Series(np.where(entries.values, idx_arr, np.nan), index=df.index)
    last_entry_pos = entry_pos_raw.ffill()
    bars_since_entry = idx_arr - last_entry_pos.values  # NaN antes de la primera entrada

    # mínimo de la sesión asiática asociado a la operación abierta, propagado
    # desde la última barra de entrada hasta que llegue la siguiente entrada
    entry_low_raw = asian_low.where(entries)
    active_asian_low = entry_low_raw.ffill()

    has_open_trade = ~np.isnan(bars_since_entry) & (bars_since_entry >= 1)

    time_exit = has_open_trade & (bars_since_entry == hold_bars)
    stop_exit = has_open_trade & (df["close"] < active_asian_low)

    exits = pd.Series(time_exit | stop_exit, index=df.index).fillna(False)

    return entries.astype(bool), exits.astype(bool)