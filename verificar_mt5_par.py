"""Corre el ciclo de verificación en MT5 sobre las estrategias de PAR.

    python verificar_mt5_par.py                       -> todas las que tengan port
    python verificar_mt5_par.py PAIR_audjpy-gbpjpy... -> solo esas

Es el hermano de `verificar_mt5.py` y hace lo mismo en dos etapas, pero sobre
dos instrumentos: siembra los dos símbolos personalizados con el índice
INTERSECADO, corre la etapa 1 sobre el símbolo de A pasando el de B como
parámetro del experto, concilia apertura por apertura, y corre la etapa 2 sobre
los dos símbolos reales del bróker.

Contra la etapa 2 NO se itera: su divergencia es un resultado (decisions/0059).

POR QUÉ UN DRIVER APARTE
    El de un instrumento siembra un símbolo, lee un CSV de una fila por
    operación y concilia con `conciliar`. Aquí las tres cosas cambian, y
    meterlas en el mismo archivo con banderas dejaría el camino ya verificado de
    las 61 a merced de un error en el nuevo.
"""
import argparse
import json
import sys
import traceback
from pathlib import Path

import pandas as pd

from team_agent.agents.code_contract import compile_strategy
from team_agent.backtesting.engine import run_pair_backtest
from team_agent.config.costs import cost_for
from team_agent.data.provider import SplitProvider
from team_agent.mt5 import conciliar_par as CP
from team_agent.mt5 import metricas_par, seleccion, terminal, verificar
from team_agent.persistence.db import connect

ap = argparse.ArgumentParser()
ap.add_argument("ids", nargs="*")
ap.add_argument("--terminal", default="MetaTrader 5")
ap.add_argument("--salida", default="experiment/mt5_resultados_par.json")
ap.add_argument("--solo-etapa1", action="store_true",
                help="itera sobre nuestros datos sin gastar la corrida del bróker")
a = ap.parse_args()

t = terminal.elegir(a.terminal)
terminal.instalar_fuentes(t, Path("mql5"))
datos = SplitProvider()

todas = []
for base in ("experiment", "experiment-claude"):
    if (Path(base) / "experiment.db").exists():
        todas += [x for x in seleccion.aprobadas(
            connect(f"{base}/experiment.db"), Path(base), incluir_pares=True)
            if x.es_par]

con_port = {p.stem for p in Path("mql5/Experts").glob("PAIR_*.mq5")}

# Las mismas dos guardas que el driver de un instrumento, y por lo mismo: pedir
# una estrategia sin port produce cero operaciones y se escribiría como
# "verificada y no pasa", que es falso (decisions/0102).
if a.ids:
    sin_port = sorted(set(a.ids) - con_port)
    if sin_port:
        sys.exit(f"Sin port en mql5/Experts: {', '.join(sin_port)}.\n"
                 "Escribir el .mq5 antes de verificar.")

elegidas = [x for x in todas if x.id in (set(a.ids) if a.ids else con_port)]
print(f"{len(elegidas)} estrategias de par con port disponible\n")

# Un par necesita los DOS símbolos en el mapa. Comprobarlo antes de sembrar:
# el fallo aparecería si no en la etapa 2, con la etapa 1 ya gastada.
instrumentos = {s for x in elegidas for s in x.symbol.split("-")}
sin_mapeo = sorted(instrumentos - set(verificar.SIMBOLOS_BROKER))
if sin_mapeo:
    sys.exit(f"Falta el símbolo del bróker para: {', '.join(sin_mapeo)}.\n"
             "Añadirlos a team_agent/mt5/verificar.py:SIMBOLOS_BROKER, "
             "verificando antes el nombre contra la historia del terminal.")

salida_json = Path(a.salida)
acumulado = (json.loads(salida_json.read_text(encoding="utf-8"))
             if salida_json.exists() else {})

for apr in elegidas:
    x, y = apr.symbol.split("-")
    print(f"{'=' * 74}\n{apr.id}  ·  {x}/{y} {apr.timeframe}\n{apr.nombre[:70]}")
    try:
        # --- lo que dice nuestro motor -----------------------------------
        mod = compile_strategy(Path(apr.code_file).read_text(encoding="utf-8"),
                               es_par=True)
        sa = datos.get(x, apr.timeframe)
        sb = datos.get(y, apr.timeframe)
        fa = pd.concat([sa.in_sample, sa.out_of_sample])
        fb = pd.concat([sb.in_sample, sb.out_of_sample])
        # El índice INTERSECADO es el que ve la estrategia y con el que se
        # siembran los dos símbolos: garantiza por construcción que la barra de
        # B existe con la misma marca de tiempo que la de A.
        idx = fa.index.intersection(fb.index)
        fa, fb = fa.loc[idx], fb.loc[idx]

        el, sl, ec, sc = mod.generate_signals(fa, fb, **apr.params)
        bt = run_pair_backtest(fa, fb, el, sl, ec, sc, x, y, apr.timeframe)

        # El motor liquida lo abierto en la última barra. Esa salida no tiene
        # barra siguiente en la que ejecutarse y no es una señal: es el final
        # del periodo. MT5 tampoco la produce.
        py, cierres_forzados = [], 0
        for _, filas in bt.portfolio.trades.records_readable.groupby("Entry Timestamp"):
            try:
                py.append(CP.Apertura.desde_vectorbt(filas, idx))
            except ValueError:
                cierres_forzados += 1
        if cierres_forzados:
            print(f"  ({cierres_forzados} cierre(s) forzado(s) al final, fuera "
                  f"de comparacion)")
        desde = idx[0].normalize()
        hasta = idx[-1].normalize() + pd.Timedelta(days=1)
        print(f"  python: {len(py)} aperturas ({len(fa)} barras intersecadas)")

        # --- etapa 1: nuestros datos --------------------------------------
        # Compilar SIEMPRE: el tester carga el .ex5 que encuentre, y un .mq5
        # editado sin recompilar corre la version anterior sin avisar.
        terminal.compilar(t, f"Experts/{apr.id}.mq5")
        custom_a = verificar.sembrar(t, x, apr.timeframe, fa)
        custom_b = verificar.sembrar(t, y, apr.timeframe, fb)
        params = {f"Inp{k.title().replace('_', '')}": v
                  for k, v in apr.params.items()}

        csv1 = verificar.correr_etapa(
            t, experto=apr.id, simbolo=custom_a, timeframe=apr.timeframe,
            params={**params, "InpSimboloB": custom_b},
            salida_csv=f"{apr.id}_e1.csv",
            desde=desde, hasta=hasta, etiqueta=f"{apr.id}_e1")
        e1 = verificar._aperturas_mt5(csv1, idx, custom_a, custom_b)

        arranque = verificar.inicio_efectivo(t, idx[0])
        py_comparable = [o for o in py if o.barra_senal_entrada >= arranque]
        saltadas = len(py) - len(py_comparable)
        res = CP.conciliar_par(py_comparable, e1, idx)
        print(f"  etapa 1: {len(e1)} aperturas | emparejadas "
              f"{res.pct_emparejadas:.2%} | misma salida "
              f"{res.pct_salida_coincide:.2%}")
        if res.malformadas:
            print(f"    ¡{len(res.malformadas)} MALFORMADAS! las dos patas al "
                  f"mismo lado: eso no es un spread")
        if res.huerfanas_mt5:
            print(f"    {len(res.huerfanas_mt5)} huérfanas de MT5 "
                  f"({res.pct_huerfanas_mt5:.2%})")
        if saltadas:
            print(f"    ({saltadas} de python fuera de comparacion: el tester "
                  f"arranco en {arranque:%Y-%m-%d} por calentamiento)")

        # --- etapa 2: el bróker de verdad ---------------------------------
        real_a = verificar.SIMBOLOS_BROKER[x]
        real_b = verificar.SIMBOLOS_BROKER[y]
        e2, reales_a, n_reales = [], None, 0
        deposito2, aviso_dep = verificar.DEPOSITO, ""
        if not a.solo_etapa1:
            # El contrato real es 1.000 veces el sembrado, asi que con el
            # deposito de la etapa 1 las dos patas caerian en el lote minimo y
            # la corrida mediria el minimo, no la estrategia (decisions/0108).
            deposito2, aviso_dep = verificar.deposito_para(t, [
                (real_a, 0.75, float(fa["close"].median())),
                (real_b, 0.50, float(fb["close"].median())),
            ])
            print(f"  deposito etapa 2: {deposito2:,.0f}"
                  + (f"  ¡{aviso_dep}!" if aviso_dep else ""))
            csv2 = verificar.correr_etapa(
                t, experto=apr.id, simbolo=real_a, timeframe=apr.timeframe,
                params={**params, "InpSimboloB": real_b},
                salida_csv=f"{apr.id}_e2.csv",
                desde=desde, hasta=hasta, etiqueta=f"{apr.id}_e2",
                deposito=deposito2)
            reales_a = verificar.barras_del_broker(t, real_a, apr.timeframe,
                                                   desde, hasta)
            reales_b = verificar.barras_del_broker(t, real_b, apr.timeframe,
                                                   desde, hasta)
            # Las métricas necesitan los dos marcos alineados: la curva valora
            # cada pata con el cierre de SU instrumento en la misma barra.
            comun = reales_a.index.intersection(reales_b.index)
            reales_a, reales_b = reales_a.loc[comun], reales_b.loc[comun]
            n_reales = len(comun)
            # Una pata por divisa: gbpjpy cotiza en yenes y eurusd en dólares,
            # así que el factor NO es común a las dos.
            e2 = (verificar._aperturas_mt5(
                      csv2, comun, real_a, real_b, deposito=deposito2,
                      factor_a=verificar.factor_divisa_serie(
                          t, real_a, apr.timeframe, comun),
                      factor_b=verificar.factor_divisa_serie(
                          t, real_b, apr.timeframe, comun))
                  if n_reales else [])
            print(f"  etapa 2: {len(e2)} aperturas sobre {real_a}/{real_b} "
                  f"({n_reales} barras comunes del bróker, {len(fa)} nuestras)")

        # --- métricas, siempre con el mismo código ------------------------
        fees_a, fees_b = cost_for(x).fees, cost_for(y).fees
        m_py = metricas_par.calcular_par(py, fa, fb, apr.timeframe, fees_a, fees_b)
        m_e1 = (metricas_par.calcular_par(e1, fa, fb, apr.timeframe, fees_a, fees_b)
                if e1 else None)
        # En la etapa 2 el tester ya cobró spread y swap: fees 0 o se cobra dos veces.
        m_e2 = (metricas_par.calcular_par(e2, reales_a, reales_b, apr.timeframe,
                                          0.0, 0.0) if e2 else None)

        campos = [k for k in m_py.__dataclass_fields__
                  if isinstance(getattr(m_py, k), (int, float))]
        tabla = {k: [float(getattr(m_py, k)),
                     float(getattr(m_e1, k)) if m_e1 else None,
                     float(getattr(m_e2, k)) if m_e2 else None] for k in campos}

        c_py = metricas_par.curva_equity_par(py, fa, fb, fees_a, fees_b)
        muestra = c_py.index[:: max(1, len(c_py) // 380)]
        c_e1 = (metricas_par.curva_equity_par(e1, fa, fb, fees_a, fees_b)
                .reindex(muestra, method="ffill") if e1 else None)
        c_e2 = (metricas_par.curva_equity_par(e2, reales_a, reales_b, 0.0, 0.0)
                .reindex(muestra, method="ffill") if e2 else None)


        # --- la curva que vio MT5, con swap y comisión ---------------------
        # Es la única coherente para la etapa 2: el P&L reconstruido desde los
        # precios no ve la financiación, y en los cruces de yen el carry aporta
        # más que el precio (decisions/0113).
        cur_br, met_br = None, None
        if n_reales and csv2.exists():
            from team_agent.mt5 import curva_broker as CB
            # Con el valor por lote de cada símbolo, el lector CONTRASTA el
            # beneficio contra el movimiento de precio y devuelve vacío si no
            # cuadra. Sin dato es mejor que con un dato falso: aguas abajo eso
            # apaga la curva del bróker en vez de dibujar una mentira.
            cierres = CB.cierres_desde_csv(pd.read_csv(csv2),
                                           verificar.valor_por_lote(t, [real_a, real_b]))
            # Una corrida vieja sin la columna `resultado` devuelve lista vacía
            # y esto se queda en None sin romper nada.
            if cierres:
                cierres = [c for c in cierres if c.barra in comun]
                serie = CB.curva_broker(cierres, comun, deposito2)
                met_br = CB.resumen_broker(cierres, comun, apr.timeframe, deposito2)
                cur_br = serie.reindex(muestra, method="ffill")

        acumulado[apr.id] = {
            "nombre": apr.nombre, "simbolo": apr.symbol.upper(),
            "tf": apr.timeframe, "brokerSimbolo": f"{real_a}/{real_b}",
            "emparejadas": res.pct_emparejadas, "salida": res.pct_salida_coincide,
            "pasa": bool(res.pasa_la_puerta),
            "malformadas": len(res.malformadas),
            "huerfanasMt5": len(res.huerfanas_mt5),
            "nPy": len(py), "nPyComparable": len(py_comparable),
            "saltadasPorCalentamiento": saltadas, "arranqueTester": str(arranque),
            "nE1": len(e1), "nE2": len(e2),
            "nBarrasPy": len(fa), "nBarrasBroker": int(n_reales),
            "depositoEtapa2": deposito2, "avisoDeposito": aviso_dep,
            "metricas": tabla,
            "metricasBroker": (None if met_br is None else
                               {k: (None if not isinstance(v, (int, float)) else float(v))
                                for k, v in met_br.__dict__.items()}),
            "curva": [[d.strftime("%Y-%m-%d"),
                       round(float(c_py.get(d, float("nan"))), 4),
                       round(float(c_e1.get(d, float("nan"))), 4) if c_e1 is not None else None,
                       round(float(c_e2.get(d, float("nan"))), 4) if c_e2 is not None else None,
                       round(float(cur_br.get(d, float("nan"))), 4) if cur_br is not None else None]
                      for d in muestra],
        }
        marca = "PASA" if acumulado[apr.id]["pasa"] else "NO PASA"
        print(f"  {marca} la puerta | Sharpe {tabla['sharpe_ratio'][0]:.3f} "
              f"-> e1 {tabla['sharpe_ratio'][1]} -> e2 {tabla['sharpe_ratio'][2]}")
    except Exception as exc:  # noqa: BLE001
        print(f"  ERROR: {type(exc).__name__}: {exc}")
        traceback.print_exc(limit=3)
        acumulado[apr.id] = {"nombre": apr.nombre,
                             "error": f"{type(exc).__name__}: {exc}"}

    salida_json.write_text(json.dumps(acumulado, ensure_ascii=False),
                           encoding="utf-8")

print(f"\nresultados en {salida_json}")
