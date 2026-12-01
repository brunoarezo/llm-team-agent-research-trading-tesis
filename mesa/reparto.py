"""El reparto del presupuesto de envíos por el mapa de terreno (decisions/0155).

QUÉ RESUELVE
    La memoria solo prohíbe: nunca dice dónde SÍ mirar. Con el mapa de la
    Parte B cada idea cae en una celda (familia × timeframe × instrumento) y
    cada celda en una categoría:
      con_base  la celda, o su familia en ese timeframe, ya tiene una aprobada;
      nueva     la celda no tiene ningún envío y su familia en ese timeframe no
                tiene ni aprobadas ni saturación (la familia "otros", la de
                los type desconocidos, nunca es nueva: sería un atajo);
      saturada  la celda lleva >= 4 envíos sin aprobadas, o su familia en ese
                timeframe >= 10 sin aprobadas;
      libre     el resto.
    Si una celda cumple dos a la vez manda este orden: saturada por la celda
    → con base → saturada por la marginal → nueva → libre. Una celda con 4
    envíos sin nada es saturada aunque su familia tenga base: la base está en
    otra celda, no en esta.

UNA SOLA DEFINICIÓN DE CELDA
    La familia, el instrumento agregado y la marginal salen de
    `team_agent.agents.terreno` (`familia_de_tipo`, `instrumento_agregado`,
    `celda_de`, `marginal`), lo mismo que usa `consultar_vecindario`: quien
    propone y el reparto ven la misma celda para la misma idea.

QUÉ ES DURO Y QUÉ NO
    Las cuotas mínimas (con base, nuevas) son BLANDAS: se dicen y se miden.
    Imponerlas quitaría la agencia que el experimento mide. El máximo de
    saturadas es DURO: lo aplica el laboratorio al recibir el envío.

EN FRÍO
    Sin ninguna aprobada en el mapa no hay celdas con base: el mínimo de
    explotación pasa a libre, y el texto lo dice.

Todo lo que este módulo escribe son enteros: nada de métricas ni nombres.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

from team_agent.agents.terreno import (
    MapaTerreno, celda_de, familia_de_tipo, instrumento_agregado, marginal)

CeldaClave = tuple[str, str, str]           # (familia, timeframe, instrumento agregado)
CATEGORIAS = ("con_base", "nueva", "saturada", "libre")
SIN_MAPA = "sin_mapa"                      # categoría cuando la sesión no ve el terreno

SATURADA_CELDA_MIN_ENVIOS = 4
SATURADA_MARGINAL_MIN_ENVIOS = 10
MAX_CELDAS_LISTADAS = 10
# Donde `familia_de` deja los prefijos desconocidos. Nunca es "nueva" ni "con
# base": solo libre, o saturada por los recuentos de la propia celda.
FAMILIA_SIN_CLASIFICAR = "otros"


def _redondear(x: float) -> int:
    """Redondeo comercial: `round` de Python redondea al par en los .5."""
    return int(x + 0.5)


def celda_de_idea(idea) -> CeldaClave:
    """La celda en la que el mapa contará esta idea cuando se envíe.

    Misma regla que `consultar_vecindario`: familia por `familia_de_tipo`,
    timeframe en minúsculas, y el instrumento por `instrumento_agregado`; un
    par, por sus dos primeros instrumentos (sin ordenar las patas: el
    agregado ya ordena las dos clases de activo)."""
    instrumentos = [str(s).strip().lower() for s in idea.instruments][:2]
    symbol = "-".join(instrumentos)
    timeframe = (idea.timeframe or "").strip().lower()
    return (familia_de_tipo(idea.type), timeframe, instrumento_agregado(symbol))


@dataclass(frozen=True)
class Clasificacion:
    celdas: dict[CeldaClave, tuple[int, int]]            # (envíos, aprobadas)
    marginales: dict[tuple[str, str], tuple[int, int]]   # (familia, timeframe) -> (envíos, aprobadas)
    en_frio: bool

    def categoria(self, clave: CeldaClave) -> str:
        envios, aprobadas = self.celdas.get(clave, (0, 0))
        m_envios, m_aprobadas = self.marginales.get(clave[:2], (0, 0))
        if envios >= SATURADA_CELDA_MIN_ENVIOS and aprobadas == 0:
            return "saturada"
        if clave[0] == FAMILIA_SIN_CLASIFICAR:
            # Un `type` inventado cae aquí: si contara como nueva, bastaría con
            # inventarlo para llenar el mínimo de nuevas.
            return "libre"
        if aprobadas or m_aprobadas:
            return "con_base"
        if m_envios >= SATURADA_MARGINAL_MIN_ENVIOS:
            return "saturada"
        if envios == 0:
            return "nueva"
        return "libre"


def clasificar(mapa: MapaTerreno) -> Clasificacion:
    """Recuentos por celda (`celda_de`) y por familia × timeframe (`marginal`)."""
    celdas: dict[CeldaClave, tuple[int, int]] = {}
    marginales: dict[tuple[str, str], tuple[int, int]] = {}
    for c in mapa.celdas:
        clave = (c.familia, c.timeframe, c.instrumento)
        if clave not in celdas:
            exacta = celda_de(mapa, *clave)
            celdas[clave] = (exacta.envios, exacta.aprobadas)
        if clave[:2] not in marginales:
            m = marginal(mapa, c.familia, c.timeframe)
            marginales[clave[:2]] = (m.envios, m.aprobadas)
    return Clasificacion(celdas, marginales, en_frio=not any(c.aprobadas for c in mapa.celdas))


@dataclass(frozen=True)
class Cuotas:
    presupuesto: int
    con_base_min: int
    nuevas_min: int
    saturadas_max: int
    por_celda_max: int
    por_celda_nueva_max: int = 2


def cuotas(p: int) -> Cuotas:
    """P=23: 8 con base, 5 nuevas, 2 saturadas, 4 por celda; P=6: 2/1/1/2."""
    return Cuotas(presupuesto=p, con_base_min=_redondear(0.35 * p), nuevas_min=_redondear(0.2 * p),
                  saturadas_max=max(1, _redondear(0.08 * p)),
                  por_celda_max=max(2, _redondear(0.17 * p)))


def _etiqueta(clave: CeldaClave) -> str:
    return " ".join(clave)


def _origen_del_mapa(mapa: MapaTerreno) -> str:
    """De dónde salen los recuentos, sin decir "hasta la sesión N" a secas.

    Mismo criterio que `terreno._encabezado` (H7): en un mapa fundido N sería
    una sesión del control y la mesa leería que lleva N sesiones."""
    origen = getattr(mapa, "fundido", None)
    if origen is None:
        return "el mapa cuenta lo que el equipo ya envió en sus sesiones anteriores"
    if origen.hasta_propia is None:
        propias = "sin el recuento de las sesiones propias"
    elif origen.hasta_propia > 0:
        propias = f"más las sesiones propias hasta la {origen.hasta_propia}"
    else:
        propias = "todavía sin sesiones propias"
    return (f"el mapa cuenta lo ya enviado: el equipo de control hasta su sesión "
            f"{origen.hasta_base}, {propias}")


def texto_para_el_lider(mapa: MapaTerreno, c: Cuotas, cl: Clasificacion) -> str:
    lineas = [
        f"PLAN DE REPARTO DE ESTA SESIÓN ({c.presupuesto} envíos; {_origen_del_mapa(mapa)})",
        "Cada idea cae en una celda: familia × timeframe × instrumento (un par cuenta por la "
        "clase de activo de sus dos patas; la familia sale de las primeras letras de type).",
    ]
    if cl.en_frio:
        lineas.append(f"- con base: todavía no hay ninguna aprobada en el mapa, así que no hay celdas "
                      f"con base y los {c.con_base_min} envíos de ese mínimo pasan a libre.")
    else:
        lineas.append(f"- con base (la celda, o su familia en ese timeframe, ya tiene alguna "
                      f"aprobada): al menos {c.con_base_min} envíos.")
    lineas += [
        f"- nuevas (celdas sin ningún envío cuya familia en ese timeframe no tiene ni aprobadas "
        f"ni saturación): al menos {c.nuevas_min}, y no más de {c.por_celda_nueva_max} en una "
        "misma celda nueva. Un type que no es de ninguna familia conocida nunca cuenta como nueva.",
        f"- saturadas ({SATURADA_CELDA_MIN_ENVIOS} envíos o más sin ninguna aprobada en la celda, o "
        f"{SATURADA_MARGINAL_MIN_ENVIOS} o más sin ninguna en su familia en ese timeframe): como máximo "
        f"{c.saturadas_max}, y SOLO como iteración de un envío caído de esta sesión (con "
        "iteracion_de) cuando el forense demostró una causa de construcción. Cualquier otro "
        "envío a una celda saturada vuelve como celda_saturada sin gastar.",
        f"- una celda con {SATURADA_CELDA_MIN_ENVIOS} o más envíos sin aprobadas es saturada "
        "aunque su familia tenga base.",
        f"- en una misma celda, no más de {c.por_celda_max} envíos.",
        "Los mínimos son una guía y se miden; el máximo de saturadas lo aplica el laboratorio.",
    ]
    con_base = sorted(((k, v) for k, v in cl.celdas.items() if v[1] > 0),
                      key=lambda kv: (-kv[1][1], -kv[1][0], kv[0]))
    if con_base:
        lineas.append("CELDAS CON BASE (aprobadas de envíos):")
        lineas += [f"  {_etiqueta(k)}: {a} de {e}" for k, (e, a) in con_base[:MAX_CELDAS_LISTADAS]]
    # Un par familia × timeframe saturado satura TODAS sus celdas, también las
    # nunca probadas: se lista entero (son pocos), no solo las celdas más
    # cargadas. "otros" no es una familia que se pueda elegir: no se lista.
    familias_saturadas = sorted(
        ((k, e) for k, (e, a) in cl.marginales.items()
         if e >= SATURADA_MARGINAL_MIN_ENVIOS and a == 0 and k[0] != FAMILIA_SIN_CLASIFICAR),
        key=lambda ke: (-ke[1], ke[0]))
    if familias_saturadas:
        lineas.append("FAMILIA × TIMEFRAME SATURADAS (envíos, ninguna aprobada):")
        lineas += [f"  {f} {tf}: {e}" for (f, tf), e in familias_saturadas]
    saturadas = sorted(((k, v) for k, v in cl.celdas.items() if cl.categoria(k) == "saturada"),
                       key=lambda kv: (-kv[1][0], kv[0]))
    if saturadas:
        lineas.append("CELDAS SATURADAS (envíos, ninguna aprobada):")
        lineas += [f"  {_etiqueta(k)}: {e}" for k, (e, _) in saturadas[:MAX_CELDAS_LISTADAS]]
    return "\n".join(lineas)


def estado_del_reparto(enviadas: list[tuple[CeldaClave, str]], c: Cuotas) -> str:
    """Cómo va el reparto de ESTA sesión; vuelve al Líder por consultar_memoria."""
    if not enviadas:
        return "Todavía no hay envíos en esta sesión."
    por_cat = Counter(cat for _, cat in enviadas)
    por_celda = Counter(clave for clave, _ in enviadas)
    mas = ", ".join(f"{_etiqueta(k)} {n}" for k, n in por_celda.most_common(3))
    return (f"Envíos de esta sesión por categoría: con base {por_cat['con_base']} (mínimo "
            f"{c.con_base_min}), nuevas {por_cat['nueva']} (mínimo {c.nuevas_min}), saturadas "
            f"{por_cat['saturada']} (máximo {c.saturadas_max}), libres {por_cat['libre']}. "
            f"Celdas con más envíos: {mas} (máximo {c.por_celda_max} por celda).")
