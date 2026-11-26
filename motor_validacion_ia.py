#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
======================================================================
UNIVERSIDAD CENFOTEC - ESCUELA DE FUNDAMENTOS DE COMPUTACIÓN
CURSO: MATEMÁTICA DISCRETA 1 (FUN-03) - SECCIÓN FCV1 - C3-2026
DOCENTE: ALEJANDRA SOLÍS CAMACHO
MOTOR DE VALIDACIÓN LÓGICA: EL ANALISTA DE MODELOS DE IA
ESTUDIANTE: ALLAN LAURENT
======================================================================

Descripción:
    Sistema experto basado en Lógica Proposicional que valida la
    consistencia lógica de configuraciones de problemas de Aprendizaje
    Automático frente a un inventario de 9 modelos de Inteligencia
    Artificial, 7 predicados atómicos generales y una base de reglas
    compuesta (AND, OR, NOT, ->).

Uso desde consola:
    - Menú interactivo:        python motor_validacion_ia.py
    - Demostración automática: python motor_validacion_ia.py --demo
"""

import sys
from typing import Dict, List, Optional, Tuple


# --------------------------------------------------------------------
# 1. DEFINICIÓN DE PREDICADOS ATÓMICOS (7 PROPOSICIONES GENERALES)
# --------------------------------------------------------------------
PREDICADOS: Dict[str, Dict[str, str]] = {
    "p": {
        "nombre": "Aprendizaje Supervisado",
        "enunciado": "Requiere datos etiquetados para entrenamiento.",
        "pregunta": "¿El problema cuenta con datos etiquetados (Aprendizaje Supervisado)?",
    },
    "q": {
        "nombre": "Salida Categórica (Clasificación)",
        "enunciado": "Produce una salida categórica discreta.",
        "pregunta": "¿La salida objetivo del modelo es categórica discreta (Clasificación)?",
    },
    "r": {
        "nombre": "Agrupamiento sin Supervisión (Clustering)",
        "enunciado": "Agrupa observaciones en clústeres sin etiquetas previas.",
        "pregunta": "¿El problema busca agrupar datos en clústeres sin etiquetas (Clustering)?",
    },
    "s": {
        "nombre": "Alta Interpretabilidad",
        "enunciado": "Posee alta interpretabilidad intrínseca (caja blanca).",
        "pregunta": "¿Se requiere un modelo de alta interpretabilidad intrínseca (caja blanca)?",
    },
    "t": {
        "nombre": "Estructura de Árboles",
        "enunciado": "Su arquitectura se basa en árboles de decisión.",
        "pregunta": "¿La arquitectura del modelo debe basarse en árboles de decisión?",
    },
    "u": {
        "nombre": "Dependencia Geométrica / Escala",
        "enunciado": "Depende de distancias geométricas o es estrictamente sensible a la escala.",
        "pregunta": "¿El modelo opera con distancias geométricas o es sensible al escalado numérico?",
    },
    "v": {
        "nombre": "Modelo Paramétrico",
        "enunciado": "Resume el aprendizaje en un número fijo de parámetros tras entrenar.",
        "pregunta": "¿El modelo es paramétrico (número fijo de parámetros tras el entrenamiento)?",
    },
}


# --------------------------------------------------------------------
# 2. INVENTARIO DE MODELOS Y FIRMAS BINARIAS (R1 a R9)
# --------------------------------------------------------------------
INVENTARIO_MODELOS: Dict[str, Dict[str, object]] = {
    "R1": {
        "nombre": "Regresión Lineal",
        "formula": "(p ∧ ¬q ∧ ¬r ∧ s ∧ ¬t ∧ ¬u ∧ v) → Regresión_Lineal",
        "firma": {"p": True, "q": False, "r": False, "s": True, "t": False, "u": False, "v": True},
        "descripcion": "Predice valores numéricos continuos mediante una relación lineal interpretable con coeficientes fijos.",
    },
    "R2": {
        "nombre": "Naive Bayes",
        "formula": "(p ∧ q ∧ ¬r ∧ s ∧ ¬t ∧ ¬u ∧ v) → Naive_Bayes",
        "firma": {"p": True, "q": True, "r": False, "s": True, "t": False, "u": False, "v": True},
        "descripcion": "Clasificador probabilístico paramétrico basado en el teorema de Bayes con alta interpretabilidad.",
    },
    "R3": {
        "nombre": "Árbol de Decisión",
        "formula": "(p ∧ q ∧ ¬r ∧ s ∧ t ∧ ¬u ∧ ¬v) → Árbol_de_Decisión",
        "firma": {"p": True, "q": True, "r": False, "s": True, "t": True, "u": False, "v": False},
        "descripcion": "Clasificador no paramétrico de reglas jerárquicas explícitas, inmune a la escala de las variables.",
    },
    "R4": {
        "nombre": "Random Forest",
        "formula": "(p ∧ q ∧ ¬r ∧ ¬s ∧ t ∧ ¬u ∧ ¬v) → Random_Forest",
        "firma": {"p": True, "q": True, "r": False, "s": False, "t": True, "u": False, "v": False},
        "descripcion": "Ensamble no paramétrico de múltiples árboles de decisión que sacrifica interpretabilidad por precisión.",
    },
    "R5": {
        "nombre": "K-Nearest Neighbors (KNN)",
        "formula": "(p ∧ q ∧ ¬r ∧ s ∧ ¬t ∧ u ∧ ¬v) → KNN",
        "firma": {"p": True, "q": True, "r": False, "s": True, "t": False, "u": True, "v": False},
        "descripcion": "Clasificador no paramétrico basado en instancias y distancias locales, interpretable por vecindad.",
    },
    "R6": {
        "nombre": "SVM (Kernel RBF)",
        "formula": "(p ∧ q ∧ ¬r ∧ ¬s ∧ ¬t ∧ u ∧ ¬v) → SVM",
        "firma": {"p": True, "q": True, "r": False, "s": False, "t": False, "u": True, "v": False},
        "descripcion": "Clasificador de margen máximo en espacios de alta dimensión, no paramétrico con kernel RBF y sensible a escala.",
    },
    "R7": {
        "nombre": "Red Neuronal Artificial (MLP)",
        "formula": "(p ∧ q ∧ ¬r ∧ ¬s ∧ ¬t ∧ u ∧ v) → Red_Neuronal_MLP",
        "firma": {"p": True, "q": True, "r": False, "s": False, "t": False, "u": True, "v": True},
        "descripcion": "Perceptrón multicapa paramétrico de caja negra que aprende pesos fijos y requiere normalización de entradas.",
    },
    "R8": {
        "nombre": "K-Means",
        "formula": "(¬p ∧ ¬q ∧ r ∧ s ∧ ¬t ∧ u ∧ v) → K_Means",
        "firma": {"p": False, "q": False, "r": True, "s": True, "t": False, "u": True, "v": True},
        "descripcion": "Algoritmo no supervisado de clustering particional paramétrico (k centroides interpretables) basado en distancia euclidiana.",
    },
    "R9": {
        "nombre": "DBSCAN",
        "formula": "(¬p ∧ ¬q ∧ r ∧ ¬s ∧ ¬t ∧ u ∧ ¬v) → DBSCAN",
        "firma": {"p": False, "q": False, "r": True, "s": False, "t": False, "u": True, "v": False},
        "descripcion": "Algoritmo no supervisado de clustering por densidad, no paramétrico, capaz de formar clústeres de geometría arbitraria.",
    },
}


# --------------------------------------------------------------------
# 3. OPERADORES DE LÓGICA TRIVALUADA DE KLEENE (True, False, None)
# --------------------------------------------------------------------
def neg(a: Optional[bool]) -> Optional[bool]:
    """Negación lógica (¬a)."""
    return None if a is None else (not a)


def conj(a: Optional[bool], b: Optional[bool]) -> Optional[bool]:
    """Conjunción lógica (a ∧ b) con corto circuito trivaluado."""
    if a is False or b is False:
        return False
    if a is True and b is True:
        return True
    return None


def disj(a: Optional[bool], b: Optional[bool]) -> Optional[bool]:
    """Disyunción lógica (a ∨ b) con corto circuito trivaluado."""
    if a is True or b is True:
        return True
    if a is False and b is False:
        return False
    return None


def imp(a: Optional[bool], b: Optional[bool]) -> Optional[bool]:
    """Implicación condicional (a → b ≡ ¬a ∨ b)."""
    return disj(neg(a), b)


# --------------------------------------------------------------------
# 4. EVALUACIÓN DE REGLAS DE RESTRICCIÓN GLOBAL (RG1 a RG6)
# --------------------------------------------------------------------
def evaluar_reglas_globales(
    asig: Dict[str, Optional[bool]]
) -> List[Tuple[str, Optional[bool], str]]:
    """
    Evalúa las 6 reglas globales sobre una asignación completa o parcial.
    Retorna tuplas (ID_Regla, Estado, Descripción), donde Estado es:
      - True:  Regla satisfecha
      - False: Regla violada
      - None:  Indeterminada aún (lógica de Kleene)
    """
    p, q, r = asig.get("p"), asig.get("q"), asig.get("r")
    s, t, u, v = asig.get("s"), asig.get("t"), asig.get("u"), asig.get("v")

    return [
        (
            "RG1",
            imp(r, neg(p)),
            "Incompatibilidad Supervisado-Clustering (r → ¬p)",
        ),
        (
            "RG2",
            imp(q, p),
            "Requisito de Etiquetado en Clasificación (q → p)",
        ),
        (
            "RG3",
            imp(t, conj(p, conj(neg(u), neg(v)))),
            "Propiedad Estructural de Árboles (t → (p ∧ ¬u ∧ ¬v))",
        ),
        (
            "RG4",
            imp(neg(p), conj(r, u)),
            "Coherencia No Supervisada (¬p → (r ∧ u))",
        ),
        (
            "RG5",
            disj(p, r),
            "Cobertura del Dominio (p ∨ r)",
        ),
        (
            "RG6",
            imp(conj(neg(s), neg(t)), u),
            "Sensibilidad a Escala en Caja Negra sin Árboles ((¬s ∧ ¬t) → u)",
        ),
    ]


# --------------------------------------------------------------------
# 5. CLASE PRINCIPAL DEL MOTOR DE VALIDACIÓN LÓGICA
# --------------------------------------------------------------------
class MotorValidacionIA:
    """Implementa el Modo Verificación y el Modo Interactivo con Poda Lógica."""

    def __init__(self) -> None:
        self.inventario = INVENTARIO_MODELOS
        self.predicados = PREDICADOS

    @staticmethod
    def leer_booleano(prompt: str) -> bool:
        """Solicita y valida una respuesta binaria Sí/No por consola."""
        while True:
            resp = input(prompt).strip().lower()
            if resp in ("s", "si", "sí", "v", "1", "true"):
                return True
            if resp in ("n", "no", "f", "0", "false"):
                return False
            print("  Entrada no válida. Responda 's' (Sí) o 'n' (No).")

    def filtrar_candidatos(
        self, asig_parcial: Dict[str, Optional[bool]]
    ) -> List[Tuple[str, Dict[str, object]]]:
        """Retorna los modelos del inventario compatibles con la asignación parcial."""
        candidatos = []
        for reg_id, mod in self.inventario.items():
            firma = mod["firma"]
            assert isinstance(firma, dict)
            if all(val is None or firma[k] == val for k, val in asig_parcial.items()):
                candidatos.append((reg_id, mod))
        return candidatos

    def _encontrar_mas_cercano(
        self, vector_asig: Dict[str, bool]
    ) -> Tuple[Tuple[str, str], int, List[str]]:
        """Calcula el modelo más próximo mediante distancia de Hamming."""
        min_dist = len(self.predicados) + 1
        mejor_modelo = ("", "")
        mejores_diffs: List[str] = []

        for reg_id, mod in self.inventario.items():
            firma = mod["firma"]
            assert isinstance(firma, dict)
            diffs = [
                f"{k} (esperado={'V' if firma[k] else 'F'}, recibido={'V' if vector_asig[k] else 'F'})"
                for k in self.predicados
                if vector_asig[k] != firma[k]
            ]
            if len(diffs) < min_dist:
                min_dist = len(diffs)
                mejor_modelo = (reg_id, str(mod["nombre"]))
                mejores_diffs = diffs
        return mejor_modelo, min_dist, mejores_diffs

    def verificar_configuracion(self, vector_asig: Dict[str, bool]) -> Dict[str, object]:
        """MODO VERIFICACIÓN: Evalúa una asignación completa de los 7 predicados."""
        evaluaciones = evaluar_reglas_globales(vector_asig)
        violaciones = [
            f"[{rid}] {msg}" for rid, val, msg in evaluaciones if val is False
        ]

        if not violaciones:
            for reg_id, mod in self.inventario.items():
                if mod["firma"] == vector_asig:
                    return {
                        "estado": "VÁLIDA",
                        "regla": reg_id,
                        "formula": mod["formula"],
                        "modelo": mod["nombre"],
                        "descripcion": mod["descripcion"],
                    }

        mas_cercano, dist, diffs = self._encontrar_mas_cercano(vector_asig)
        if not violaciones:
            violaciones.append(
                "[INVENTARIO] La configuración cumple RG1–RG6, pero no coincide exactamente con ninguna regla R1–R9."
            )

        return {
            "estado": "INVÁLIDA",
            "violaciones": violaciones,
            "sugerencia": mas_cercano,
            "distancia": dist,
            "diferencias": diffs,
        }

    def seleccionar_siguiente_pregunta(
        self,
        candidatos: List[Tuple[str, Dict[str, object]]],
        asig_parcial: Dict[str, Optional[bool]],
    ) -> Optional[str]:
        """
        Selecciona el predicado no preguntado que logra la partición binaria
        más equilibrada (minimizando max(|C_V|, |C_F|) según el principio 2^n).
        """
        no_preguntados = [k for k, v in asig_parcial.items() if v is None]
        mejor_pred: Optional[str] = None
        min_max_cand = len(candidatos) + 1

        for pred in no_preguntados:
            c_si = sum(1 for _, m in candidatos if m["firma"][pred] is True)
            c_no = len(candidatos) - c_si
            if c_si == 0 or c_no == 0:
                continue
            max_rama = max(c_si, c_no)
            if max_rama < min_max_cand:
                min_max_cand = max_rama
                mejor_pred = pred

        return mejor_pred

    def ejecutar_modo_interactivo(
        self,
        respuestas_predisenadas: Optional[List[bool]] = None,
        orden_personalizado: Optional[List[str]] = None,
    ) -> None:
        """MODO INTERACTIVO: Preguntas binarias optimizadas con poda lógica temprana."""
        asig: Dict[str, Optional[bool]] = {k: None for k in self.predicados}
        candidatos = list(self.inventario.items())
        preguntas_cont = 0
        idx_resp = 0

        print("\n" + "=" * 72)
        print(" INICIANDO MODO INTERACTIVO (PODA LÓGICA Y OPTIMIZACIÓN 2^n)")
        print("=" * 72)
        print(f"Candidatos iniciales ({len(candidatos)}): {[m['nombre'] for _, m in candidatos]}")

        while len(candidatos) > 1 or (
            orden_personalizado is not None and idx_resp < len(orden_personalizado)
        ):
            if orden_personalizado is not None and idx_resp < len(orden_personalizado):
                pred = orden_personalizado[idx_resp]
            else:
                pred = self.seleccionar_siguiente_pregunta(candidatos, asig)

            if not pred:
                break

            preguntas_cont += 1
            info_pred = self.predicados[pred]

            if respuestas_predisenadas is not None:
                resp_bool = respuestas_predisenadas[idx_resp]
                idx_resp += 1
                print(f"\nPregunta {preguntas_cont} [{pred}]: {info_pred['pregunta']}")
                print(f"  -> Respuesta simulada: {'Sí (V)' if resp_bool else 'No (F)'}")
            else:
                resp_bool = self.leer_booleano(
                    f"\nPregunta {preguntas_cont} [{pred}]: {info_pred['pregunta']} (s/n): "
                )

            asig[pred] = resp_bool

            # Evaluación en lógica trivaluada de Kleene para poda temprana
            eval_rg = evaluar_reglas_globales(asig)
            violadas = [f"[{rid}] {msg}" for rid, val, msg in eval_rg if val is False]
            candidatos = self.filtrar_candidatos(asig)

            if violadas or len(candidatos) == 0:
                print("\n" + "!" * 72)
                print(" ¡PODA TEMPRANA ACTIVADA! ALERTA DE INCONSISTENCIA LÓGICA")
                print("!" * 72)
                print("Dictamen: CONFIGURACIÓN INVÁLIDA")
                print("Violación detectada en el estado parcial:")
                for v in violadas:
                    print(f"  * {v}")
                if not violadas:
                    print("  * Ningún modelo del inventario satisface la combinación parcial.")
                print("\nEstadísticas de Eficiencia:")
                print(f"  * Preguntas formuladas: {preguntas_cont} de 7")
                print(f"  * Preguntas ahorradas por Poda Lógica: {7 - preguntas_cont} ({(7 - preguntas_cont)/7*100:.1f}%)")
                return

            print(
                f"  -> Candidatos restantes ({len(candidatos)}): "
                f"{[m['nombre'] for _, m in candidatos]}"
            )

        if len(candidatos) == 1:
            reg_id, mod = candidatos[0]
            firma_final = mod["firma"]
            assert isinstance(firma_final, dict)
            deducidos = [
                f"{k}={'V' if firma_final[k] else 'F'}"
                for k in self.predicados
                if asig[k] is None
            ]
            for k in asig:
                if asig[k] is None:
                    asig[k] = firma_final[k]

            print("\n" + "=" * 72)
            print(" RESULTADO DEL DIAGNÓSTICO INTERACTIVO")
            print("=" * 72)
            print("Dictamen:            CONFIGURACIÓN VÁLIDA")
            print(f"Modelo Identificado: {mod['nombre']} [{reg_id}]")
            print(f"Regla Lógica:        {mod['formula']}")
            print(f"Descripción:         {mod['descripcion']}")
            print(f"Predicados deducidos automáticamente: {', '.join(deducidos)}")
            print("\nMétricas de Eficiencia:")
            print(f"  * Preguntas realizadas: {preguntas_cont} de 7")
            print(f"  * Preguntas ahorradas:  {7 - preguntas_cont} ({(7 - preguntas_cont)/7*100:.1f}% de ahorro)")

    def imprimir_reporte_verificacion(self, vector_asig: Dict[str, bool]) -> None:
        """Imprime el reporte detallado del Modo Verificación."""
        vector_str = ", ".join(
            f"{k}={'V' if vector_asig[k] else 'F'}" for k in self.predicados
        )
        print("\n" + "=" * 72)
        print(" REPORTE DE VERIFICACIÓN EXHAUSTIVA DE CONFIGURACIÓN")
        print("=" * 72)
        print(f"Vector Evaluado: ({vector_str})")

        res = self.verificar_configuracion(vector_asig)
        print(f"Dictamen Final:  {res['estado']}")

        if res["estado"] == "VÁLIDA":
            print(f"Regla Activada:  {res['regla']} -> {res['formula']}")
            print(f"Modelo Válido:   {res['modelo']}")
            print(f"Detalle Técnico: {res['descripcion']}")
        else:
            print("Reglas Incumplidas / Inconsistencias Detectadas:")
            for v in res["violaciones"]:
                print(f"  * {v}")
            rid, nom = res["sugerencia"]
            diffs_str = ", ".join(res["diferencias"])
            print(
                f"\nModelo más cercano: {nom} [{rid}] "
                f"(Distancia de Hamming: {res['distancia']} | Discrepa en: {diffs_str})"
            )


# --------------------------------------------------------------------
# 6. MODO DEMOSTRACIÓN AUTOMÁTICA Y MENÚ PRINCIPAL
# --------------------------------------------------------------------
def ejecutar_demostracion() -> None:
    """Ejecuta los 4 casos de prueba oficiales del informe técnico."""
    motor = MotorValidacionIA()
    print("=" * 72)
    print(" EJECUTANDO MODO DEMOSTRACIÓN AUTOMÁTICA (4 EVIDENCIAS)")
    print("=" * 72)

    print("\n>>> CASO 1: Verificación Exhaustiva (VÁLIDA: Árbol de Decisión)")
    v1 = {"p": True, "q": True, "r": False, "s": True, "t": True, "u": False, "v": False}
    motor.imprimir_reporte_verificacion(v1)

    print("\n>>> CASO 2: Verificación Exhaustiva (INVÁLIDA: Violación RG1 y RG3)")
    v2 = {"p": True, "q": True, "r": True, "s": True, "t": True, "u": True, "v": False}
    motor.imprimir_reporte_verificacion(v2)

    print("\n>>> CASO 3: Modo Interactivo (Convergencia Óptima a SVM Kernel RBF)")
    motor.ejecutar_modo_interactivo(respuestas_predisenadas=[False, True, False, False])

    print("\n>>> CASO 4: Modo Interactivo (Poda Temprana por Inconsistencia Lógica)")
    motor.ejecutar_modo_interactivo(
        respuestas_predisenadas=[True, True],
        orden_personalizado=["p", "r"],
    )


def menu_principal() -> None:
    """Interfaz interactiva en consola."""
    motor = MotorValidacionIA()
    while True:
        print("\n" + "=" * 56)
        print(" MOTOR DE VALIDACIÓN LÓGICA: MODELOS DE IA (FUN-03)")
        print("=" * 56)
        print("  1. Modo Verificación Exhaustiva (ingresar 7 predicados)")
        print("  2. Modo Interactivo con Poda Lógica (preguntas Sí/No)")
        print("  3. Ejecutar Demostración Automática (4 casos de prueba)")
        print("  4. Salir")
        opc = input("\nSeleccione una opción (1-4): ").strip()

        if opc == "1":
            print("\nIngrese el valor booleano (s/n) para los 7 predicados:")
            vec = {
                k: motor.leer_booleano(f"  [{k}] {info['pregunta']} (s/n): ")
                for k, info in PREDICADOS.items()
            }
            motor.imprimir_reporte_verificacion(vec)
        elif opc == "2":
            motor.ejecutar_modo_interactivo()
        elif opc == "3":
            ejecutar_demostracion()
        elif opc == "4":
            print("\nFinalizando Motor de Validación Lógica. ¡Hasta pronto!")
            break
        else:
            print("Opción inválida. Intente de nuevo.")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--demo":
        ejecutar_demostracion()
    else:
        menu_principal()
