import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Kiwi contra Aussie 2h: el impacto de la pata delgada, con malla fina
# y convergencia mas profunda para ensanchar el margen sobre el coste
#
# df_a -> nzdusd (pata delgada)
# df_b -> audusd (pata profunda)
#
# Largo del spread  = comprar nzdusd, vender audusd (spread barato)
# Corto del spread   = vender nzdusd, comprar audusd (spread caro)
# ---------------------------------------------------------------------------

PARAM_SPACE = {
    "lookback": (2, 8, "int"),      # cubre {3,4,5,6} sugeridos, malla fina interior
    "thr_bps": (10.0, 30.0, "float"),  # cubre {16,18,20,22,24} sugeridos, paso ~2bps
}

# Constantes de diseno escritas en el codigo (no son ejes de optimizacion):
_CONV_FRAC = 0.25      # fraccion de convergencia exigida para cerrar (antes 0.40)
_MAX_HOLD_BARS = 36    # tope de ciclo en barras de 2h (antes 24)
_NO_EXIT_HOUR = 0      # no se cierra nunca en la barra de las 00:00 del broker


def indicators(df_a, df_b, lookback, thr_bps):
    """
    Devuelve los valores continuos intermedios del par:
      r_a, r_b   : retornos logaritmicos de cada pata sobre 'lookback' barras
      d          : diferencial de retornos en puntos basicos (r_a - r_b) * 10000
      common_dir : 1.0 si ambas patas comparten signo de movimiento (factor
                   dolar comun) y ninguna es cero, 0.0 en caso contrario
    """
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a["close"].reindex(idx)
    close_b = df_b["close"].reindex(idx)

    r_a = np.log(close_a / close_a.shift(lookback))
    r_b = np.log(close_b / close_b.shift(lookback))

    d = (r_a - r_b) * 10000.0

    same_sign = (np.sign(r_a) == np.sign(r_b))
    nonzero = (r_a != 0.0) & (r_b != 0.0)
    common_dir = (same_sign & nonzero).astype(float)

    out = pd.DataFrame(
        {
            "r_a": r_a,
            "r_b": r_b,
            "d": d,
            "common_dir": common_dir,
        },
        index=idx,
    )
    return out


def generate_signals(df_a, df_b, lookback, thr_bps):
    """
    Entradas/salidas sobre el spread (par nzdusd/audusd 50/50).

    Entrada largo spread (spread barato): r_a<0, r_b<0, mismo signo, y
        d <= -thr_bps  -> comprar nzdusd, vender audusd
    Entrada corto spread (spread caro): r_a>0, r_b>0, mismo signo, y
        d >= +thr_bps  -> vender nzdusd, comprar audusd

    Salida: cuando |d| recalculado sobre la misma ventana 'lookback' cae a
    <= _CONV_FRAC * |d_entrada|, o al agotar _MAX_HOLD_BARS barras desde la
    entrada. La salida nunca se ejecuta en la barra de las 00:00: si la
    condicion se cumple ahi, se difiere a la siguiente barra operable, y esa
    barra de espera no cuenta como barra de tenencia.

    Una sola posicion abierta a la vez; las cuatro series son excluyentes.
    """
    ind = indicators(df_a, df_b, lookback, thr_bps)
    idx = ind.index

    r_a = ind["r_a"]
    r_b = ind["r_b"]
    d = ind["d"]
    common_dir = ind["common_dir"]

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    hours = idx.hour

    position = 0          # 0 = sin posicion, 1 = largo spread, -1 = corto spread
    entry_d_abs = 0.0
    bars_held = 0
    pending_exit = False  # salida decidida pero diferida por barra 00:00

    r_a_vals = r_a.values
    r_b_vals = r_b.values
    d_vals = d.values
    common_vals = common_dir.values
    n = len(idx)

    for t in range(n):
        ra_t = r_a_vals[t]
        rb_t = r_b_vals[t]
        d_t = d_vals[t]
        common_t = common_vals[t]
        hour_t = hours[t]

        if np.isnan(ra_t) or np.isnan(rb_t) or np.isnan(d_t):
            continue

        if position == 0:
            cheap = (common_t == 1.0) and (ra_t < 0.0) and (rb_t < 0.0) and (d_t <= -thr_bps)
            expensive = (common_t == 1.0) and (ra_t > 0.0) and (rb_t > 0.0) and (d_t >= thr_bps)

            if cheap and not expensive:
                entries_long.iloc[t] = True
                position = 1
                entry_d_abs = abs(d_t)
                bars_held = 0
                pending_exit = False
            elif expensive and not cheap:
                entries_short.iloc[t] = True
                position = -1
                entry_d_abs = abs(d_t)
                bars_held = 0
                pending_exit = False
        else:
            if pending_exit:
                # barra de espera obligatoria (anterior fue 00:00): cerrar ahora,
                # esta barra no cuenta como tenencia.
                if position == 1:
                    exits_long.iloc[t] = True
                else:
                    exits_short.iloc[t] = True
                position = 0
                entry_d_abs = 0.0
                bars_held = 0
                pending_exit = False
                continue

            bars_held += 1
            converged = abs(d_t) <= (_CONV_FRAC * entry_d_abs)
            timed_out = bars_held >= _MAX_HOLD_BARS

            if converged or timed_out:
                if hour_t == _NO_EXIT_HOUR:
                    pending_exit = True
                else:
                    if position == 1:
                        exits_long.iloc[t] = True
                    else:
                        exits_short.iloc[t] = True
                    position = 0
                    entry_d_abs = 0.0
                    bars_held = 0
                    pending_exit = False

    return entries_long, exits_long, entries_short, exits_short