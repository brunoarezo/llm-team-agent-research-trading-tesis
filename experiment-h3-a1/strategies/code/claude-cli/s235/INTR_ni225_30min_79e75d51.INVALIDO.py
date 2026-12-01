import pandas as pd
import numpy as np

# ---------------------------------------------------------------------------
# Patrón intradía NI225: compra en la reapertura de la tarde (tras la pausa
# de mediodía de la bolsa de Tokio) cuando la mañana cerró con un retorno muy
# negativo respecto a su volatilidad histórica reciente.
#
# Se asume que el índice de df son timestamps naive en UTC (JST = UTC+9).
# Horario de la bolsa de Tokio (contado), sesión extendida vigente desde
# nov-2024: mañana 09:00-11:30 JST y tarde 12:30-15:30 JST.
#   Mañana : 00:00 - 02:30 UTC  -> minute_of_day en [0, 150)
#   Pausa  : 02:30 - 03:30 UTC  -> minute_of_day en [150, 210)  (sin operar)
#   Tarde  : 03:30 - 06:30 UTC  -> minute_of_day en [210, 390)
# Estas horas son hechos de calendario del mercado, no parámetros libres.
# ---------------------------------------------------------------------------

_MORNING_OPEN_MIN = 0
_MORNING_CLOSE_MIN = 150   # 11:30 JST (exclusivo)
_AFTERNOON_OPEN_MIN = 210  # 12:30 JST
_AFTERNOON_CLOSE_MIN = 390  # 15:30 JST (exclusivo)

PARAM_SPACE = {
    "umbral": (0.3, 3.0, "float"),   # múltiplo de la desviación típica de retornos de mañana
    "ventana": (10, 60, "int"),      # nº de sesiones previas usadas para la desviación típica
    "hold_bars": (1, 6, "int"),      # barras de 30min mantenidas tras la entrada (capado por fin de sesión)
}


def _session_building_blocks(df):
    """Calcula las piezas comunes a indicators() y generate_signals()."""
    idx = df.index
    day_key = idx.normalize()
    minute_of_day = idx.hour * 60 + idx.minute

    is_morning = (minute_of_day >= _MORNING_OPEN_MIN) & (minute_of_day < _MORNING_CLOSE_MIN)
    is_afternoon = (minute_of_day >= _AFTERNOON_OPEN_MIN) & (minute_of_day < _AFTERNOON_CLOSE_MIN)

    # --- Retorno de la mañana por sesión (open de la 1a barra -> close de la última) ---
    morning_only = pd.DataFrame({"open": df["open"], "close": df["close"]}).loc[is_morning]
    morning_only_day = morning_only.index.normalize()
    morning_agg = morning_only.groupby(morning_only_day).agg(o=("open", "first"), c=("close", "last"))
    daily_ret_morning = morning_agg["c"] / morning_agg["o"] - 1.0  # una fila por sesión con datos de mañana

    # Broadcast ingenuo del retorno de mañana a todas las barras de ese día
    ret_morning_naive = daily_ret_morning.reindex(day_key).to_numpy()

    # Solo se "revela" a partir del timestamp de la última barra de mañana de ese día
    # (para no filtrar el dato hacia barras anteriores de la propia mañana).
    idx_series = pd.Series(idx, index=idx)
    last_morning_time = idx_series.where(is_morning).groupby(day_key).transform("max")
    reveal_mask = (idx_series >= last_morning_time).to_numpy()
    ret_morning = np.where(reveal_mask, ret_morning_naive, np.nan)

    # --- Desviación típica de los retornos de mañana de las N sesiones previas ---
    # (se calcula abajo en generate_signals/indicators con el parámetro 'ventana',
    #  aquí solo devolvemos la serie diaria bruta para reutilizarla)

    # --- Numeración de barra dentro del tramo de tarde (0 = barra de reapertura) ---
    afternoon_flag = pd.Series(np.where(is_afternoon, 1, 0), index=idx)
    afternoon_cum = afternoon_flag.groupby(day_key).cumsum() - 1.0
    afternoon_bar_num = np.where(is_afternoon, afternoon_cum.to_numpy(), np.nan)

    afternoon_bar_num_series = pd.Series(afternoon_bar_num, index=idx)
    max_afternoon_bar_num = afternoon_bar_num_series.groupby(day_key).transform("max").to_numpy()

    return {
        "day_key": day_key,
        "minute_of_day": minute_of_day,
        "daily_ret_morning": daily_ret_morning,
        "ret_morning": ret_morning,
        "afternoon_bar_num": afternoon_bar_num,
        "max_afternoon_bar_num": max_afternoon_bar_num,
    }


def indicators(df, umbral, ventana, hold_bars):
    blocks = _session_building_blocks(df)
    day_key = blocks["day_key"]

    daily_std = blocks["daily_ret_morning"].rolling(ventana, min_periods=ventana).std()
    daily_std_prev = daily_std.shift(1)  # excluye la sesión actual: solo historia pasada
    std_morning_roll = daily_std_prev.reindex(day_key).to_numpy()

    ret_morning = blocks["ret_morning"]
    threshold = -umbral * std_morning_roll

    exit_target = np.minimum(float(hold_bars), blocks["max_afternoon_bar_num"])

    out = pd.DataFrame(
        {
            "minute_of_day": blocks["minute_of_day"].astype(float),
            "ret_morning": ret_morning,
            "std_morning_roll": std_morning_roll,
            "threshold": threshold,
            "afternoon_bar_num": blocks["afternoon_bar_num"],
            "max_afternoon_bar_num": blocks["max_afternoon_bar_num"],
            "exit_target_bar": exit_target,
        },
        index=df.index,
    )
    return out


def generate_signals(df, umbral, ventana, hold_bars):
    blocks = _session_building_blocks(df)
    day_key = blocks["day_key"]

    daily_std = blocks["daily_ret_morning"].rolling(ventana, min_periods=ventana).std()
    daily_std_prev = daily_std.shift(1)
    std_morning_roll = daily_std_prev.reindex(day_key).to_numpy()

    ret_morning = blocks["ret_morning"]
    afternoon_bar_num = blocks["afternoon_bar_num"]
    max_afternoon_bar_num = blocks["max_afternoon_bar_num"]

    valid = (~np.isnan(ret_morning)) & (~np.isnan(std_morning_roll)) & (std_morning_roll > 0)
    cond_thresh = ret_morning < (-umbral * std_morning_roll)

    is_reopen_bar = afternoon_bar_num == 0
    entries_arr = is_reopen_bar & cond_thresh & valid
    entries_arr = np.where(np.isnan(afternoon_bar_num), False, entries_arr)

    entries = pd.Series(entries_arr, index=df.index).fillna(False).astype(bool)

    session_has_entry = entries.groupby(day_key).transform("max")

    exit_target = np.minimum(float(hold_bars), max_afternoon_bar_num)
    is_afternoon_row = ~np.isnan(afternoon_bar_num)
    exits_arr = is_afternoon_row & (afternoon_bar_num == exit_target) & session_has_entry.to_numpy()
    exits_arr = np.where(np.isnan(afternoon_bar_num), False, exits_arr)

    exits = pd.Series(exits_arr, index=df.index).fillna(False).astype(bool)

    return entries, exits