# =============================================================================
# Módulo de Evaluación - Evaluación de la Calidad de Recomendaciones
# =============================================================================
# Este módulo implementa métricas para evaluar la calidad del sistema
# de recomendación, específicamente Precision@K.
# =============================================================================

import pandas as pd
from src.recomendador import recomendar_cursos


def precision_at_k(usuario_id, curso_relevante, recomendaciones_df, k=5):
    # Calcula si un curso relevante aparece en el top-k de recomendaciones
    # Retorna 0 si no hay recomendaciones
    if recomendaciones_df.empty:
        return 0

    # Obtener los top-k cursos recomendados
    top_k = recomendaciones_df.head(k)["curso_id"].tolist()
    # Retorna 1 si el curso relevante está en top-k, 0 si no
    return 1 if curso_relevante in top_k else 0


def evaluar_precision_global(k=5):
    # Evalúa la precisión global del sistema de recomendación
    interacciones = pd.read_csv("data/interacciones.csv")

    # Filtrar cursos considerados relevantes (completados o con alto progreso)
    interacciones_relevantes = interacciones[
        (interacciones["completado"] == 1) | (interacciones["progreso"] >= 80)
    ]

    resultados = []

    # Procesar cada usuario con cursos relevantes
    usuarios = interacciones_relevantes["usuario_id"].unique()

    for usuario_id in usuarios:
        # Obtener cursos relevantes del usuario
        cursos_usuario = interacciones_relevantes[
            interacciones_relevantes["usuario_id"] == usuario_id
        ]["curso_id"].tolist()

        # Saltar usuario si no tiene cursos relevantes
        if len(cursos_usuario) == 0:
            continue

        # Usar el primer curso relevante como referencia
        curso_relevante = cursos_usuario[0]

        try:
            # Generar recomendaciones para el usuario
            recomendaciones_df, _, _ = recomendar_cursos(usuario_id, top_n=k)
            # Evaluar precision@k
            precision = precision_at_k(usuario_id, curso_relevante, recomendaciones_df, k=k)

            # Guardar resultado
            resultados.append({
                "usuario_id": usuario_id,
                "curso_relevante": curso_relevante,
                "precision_at_k": precision
            })

        except Exception as e:
            # Si hay error, registrar precision 0
            resultados.append({
                "usuario_id": usuario_id,
                "curso_relevante": curso_relevante,
                "precision_at_k": 0
            })

    # Convertir resultados a DataFrame
    resultados_df = pd.DataFrame(resultados)

    # Calcular precisión media
    precision_media = resultados_df["precision_at_k"].mean() if not resultados_df.empty else 0

    return resultados_df, precision_media


# Ejecutar evaluación si se ejecuta como script principal
if __name__ == "__main__":
    # Evaluar el sistema de recomendación
    resultados_df, precision_media = evaluar_precision_global(k=5)

    print("Resultados de evaluación por usuario:")
    print(resultados_df)

    # Mostrar métrica de evaluación
    print(f"\nPrecisión media@5: {precision_media:.2f}")

    # Guardar resultados en archivo CSV
    resultados_df.to_csv("data/evaluacion_precision_at_5.csv", index=False)
    print("\nArchivo guardado: data/evaluacion_precision_at_5.csv")