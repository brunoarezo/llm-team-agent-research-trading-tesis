import numpy as np
import pandas as pd
import math

# ---------------------------------------------------------------------------
# Estrategia de PAR: reversion del rezago de apertura europea, DAX vs S&P500
#
# Spread = log(gdaxi) - log(sp500) sobre barras de 1h.
# "Largo" el spread = largo gdaxi / corto sp500.
# "Corto" el spread = corto gdaxi / largo sp500.
#
# df_a = gdaxi, df_b = sp500 (orden fijado por el enunciado: "Instrumentos:
# gdaxi, sp500").
# ---------------------------------------------------------------------------

PARAM_SPACE = {
    "ventana": (40, 300, "int"),      # ventana movil (barras 1h) para media/desv. del spread (~120 = ~2 semanas)
    "z_in": (0.8, 2.5, "float"),      # umbral de entrada del z-score (~1.5)
    "z_out": (0.1, 1.0, "float"),     # umbral de cierre por reversion del z-score (~0.4)
    "z_stop": (2.0, 5.0, "float"),    # umbral de stop por rotura del z-score (~3.5)
    "d_mom": (0.3, 2.5, "float"),     # variacion minima de z en la ventana de apertura para confirmar que es un evento de apertura (~1.0)
}

# Lookback fijo (no parametro libre): coincide con el ancho de la propia
# ventana de apertura europea (08:00-11:00 Londres = 3 barras de 1h). No se
# expone como hiperparametro porque su significado esta ligado a esa
# ventana horaria fija, no es un grado de libertad independiente.
_H_MOM = 3


def _to_tz(index, tz):
    # Los timestamps de entrada se asumen naive-UTC si no llevan tz; se
    # convierten a la zona horaria pedida solo para poder filtrar por hora
    # local. No usa nada del futuro: es una transformacion determinista de
    # la propia marca de tiempo de la barra actual.
    if index.tz is None:
        idx = index.tz_localize("UTC")
    else:
        idx = index
    return idx.tz_convert(tz)


def _compute_core(df_a, df_b, ventana, z_in, z_out, z_stop, d_mom):
    idx = df_a.index

    close_a = df_a["close"]
    close_b = df_b["close"].reindex(idx)

    spread = np.log(close_a) - np.log(close_b)

    spread_mean = spread.rolling(ventana, min_periods=ventana).mean()
    spread_std = spread.rolling(ventana, min_periods=ventana).std()

    zscore = (spread - spread_mean) / spread_std
    zscore = zscore.replace([np.inf, -np.inf], np.nan)

    # Variacion del z-score en las ultimas _H_MOM barras: usa solo pasado
    # (shift positivo), nunca informacion futura.
    zscore_change = zscore - zscore.shift(_H_MOM)

    london_time = _to_tz(idx, "Europe/London")
    ny_time = _to_tz(idx, "America/New_York")

    entry_window = pd.Series(
        london_time.hour.isin([8, 9, 10]), index=idx
    )
    forced_exit_time = pd.Series(ny_time.hour == 15, index=idx)

    out = pd.DataFrame(
        {
            "spread": spread,
            "spread_mean": spread_mean,
            "spread_std": spread_std,
            "zscore": zscore,
            "zscore_change": zscore_change,
            "entry_window": entry_window.astype(int),
            "forced_exit_time": forced_exit_time.astype(int),
        },
        index=idx,
    )
    return out


def indicators(df_a, df_b, ventana, z_in, z_out, z_stop, d_mom):
    return _compute_core(df_a, df_b, ventana, z_in, z_out, z_stop, d_mom)


def generate_signals(df_a, df_b, ventana, z_in, z_out, z_stop, d_mom):
    ind = _compute_core(df_a, df_b, ventana, z_in, z_out, z_stop, d_mom)

    zscore = ind["zscore"]
    zscore_change = ind["zscore_change"]
    entry_window = ind["entry_window"].astype(bool)
    forced_exit_time = ind["forced_exit_time"].astype(bool)

    # --- Entradas ---
    # Spread barato (largo gdaxi / corto sp500): z muy negativo y ademas se
    # ha estirado hacia abajo en las ultimas _H_MOM barras (evento de
    # apertura, no arrastre de dias previos).
    cond_long = (zscore < -z_in) & (zscore_change < -d_mom)
    entries_long = (cond_long & entry_window).fillna(False)

    # Spread caro (corto gdaxi / largo sp500): simetrico.
    cond_short = (zscore > z_in) & (zscore_change > d_mom)
    entries_short_raw = (cond_short & entry_window).fillna(False)
    # z_in > 0 hace que cond_long y cond_short ya sean mutuamente
    # excluyentes por construccion; se refuerza de forma explicita.
    entries_short = entries_short_raw & ~entries_long

    # --- Salidas ---
    # Cierre por reversion (|z| < z_out), por stop (|z| > z_stop) o forzado
    # al final de la sesion regular americana (misma barra para ambos lados).
    exits_long_raw = ((zscore > -z_out) | (zscore < -z_stop) | forced_exit_time).fillna(False)
    exits_short_raw = ((zscore < z_out) | (zscore > z_stop) | forced_exit_time).fillna(False)

    # Se garantiza exclusividad total entre las cuatro series: una entrada
    # nunca coincide con una salida en la misma barra, y exit_long tiene
    # prioridad sobre exit_short si ambas condiciones de reversion se tocan
    # a la vez (z cerca de cero).
    exits_long = exits_long_raw & ~entries_long & ~entries_short
    exits_short = exits_short_raw & ~entries_long & ~entries_short & ~exits_long

    entries_long = entries_long.fillna(False)
    exits_long = exits_long.fillna(False)
    entries_short = entries_short.fillna(False)
    exits_short = exits_short.fillna(False)

    return entries_long, exits_long, entries_short, exits_short