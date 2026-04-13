# =============================================================================
# Módulo de Recomendador - Sistema de Recomendación Colaborativa
# =============================================================================
# Este módulo implementa un sistema de filtrado colaborativo
# basado en clustering para recomendar cursos personalizados.
# Estrategia: recomendar cursos de usuarios similares en el mismo cluster.
# =============================================================================

import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity


def cargar_datos_recomendador():
    # Cargar datos necesarios para el sistema de recomendación
    interacciones = pd.read_csv("data/interacciones.csv")
    cursos = pd.read_csv("data/cursos.csv")
    usuarios_clusterizados = pd.read_csv("data/usuarios_clusterizados.csv")
    return interacciones, cursos, usuarios_clusterizados


def crear_score_interes(interacciones):
    # Crear score de interés basado en progreso y valoración del usuario
    # Score = progreso + (valoración * peso)
    interacciones = interacciones.copy()
    # Asignar un peso a la valoración para que tenga impacto significativo en el score (20 es un valor arbitrario que se
    # puede ajustar según la importancia deseada)
    interacciones["score"] = interacciones["progreso"] + interacciones["valoracion_usuario"] * 20
    return interacciones


def crear_matriz_usuario_curso(interacciones):
    # Crear matriz de usuario-curso con scores de interés
    # Filas: usuarios, Columnas: cursos, Valores: scores de interés
    # pivot_table sirve para transformar el DataFrame de interacciones en una matriz donde cada fila representa un usuario, 
    # cada columna representa un curso y los valores son los scores de interés calculados previamente. fill_value=0 asegura que
    # si un usuario no ha interactuado con un curso, el valor se rellene con 0 en lugar de NaN.
    return interacciones.pivot_table(
        index="usuario_id",
        columns="curso_id",
        values="score",
        fill_value=0  # Rellenar valores faltantes con 0
    )


def obtener_usuarios_mismo_cluster(usuario_id, usuarios_clusterizados):
    # Obtener el cluster del usuario objetivo
    # .loc[] se utiliza para acceder a filas y columnas específicas del DataFrame. En este caso, se busca la fila donde "usuario_id"
    # es igual al usuario_id proporcionado, y se selecciona la columna "cluster". El resultado es un array, por lo que se accede al 
    # primer elemento con [0] para obtener el valor del cluster.
    cluster_usuario = usuarios_clusterizados.loc[
        usuarios_clusterizados["usuario_id"] == usuario_id, "cluster"
    ].values[0]

    # Obtener todos los usuarios en el mismo cluster
    # .tolist() se utiliza para convertir la serie resultante en una lista de IDs de usuarios que pertenecen al mismo cluster que el usuario objetivo.
    usuarios_mismo_cluster = usuarios_clusterizados[
        usuarios_clusterizados["cluster"] == cluster_usuario
    ]["usuario_id"].tolist()

    return cluster_usuario, usuarios_mismo_cluster


def calcular_similitud(usuario_id, matriz_filtrada):
    # Calcular similitud coseno entre el usuario y otros usuarios
    # cosine_similarity calcula la similitud coseno entre las filas de la matriz_filtrada, que representa las interacciones de los usuarios con los cursos.
    #  El resultado es una matriz de similitud donde cada elemento (i, j) representa la similitud entre el usuario i y el usuario j. Luego, se crea un 
    # DataFrame para facilitar la manipulación de las similitudes, con índices y columnas correspondientes a los IDs de usuario.
    similitudes = cosine_similarity(matriz_filtrada)
    # Crear DataFrame con las similitudes
    df_similitudes = pd.DataFrame(
        similitudes,
        index=matriz_filtrada.index,
        columns=matriz_filtrada.index
    )
    # Retornar similitudes ordenadas descendentemente
    return df_similitudes[usuario_id].sort_values(ascending=False)


def obtener_usuarios_similares(similitudes_usuario, max_usuarios=3):
    # Obtener los usuarios más similares excluyendo al usuario objetivo
    # .head(max_usuarios) se utiliza para seleccionar los primeros max_usuarios usuarios más similares después de ordenar las similitudes en orden descendente. 
    # reset_index() se utiliza para convertir el índice del DataFrame (que en este caso es el ID de usuario) en una columna normal, lo que facilita la manipulación posterior. Luego, se renombran las columnas para que sean más descriptivas: "usuario_id" para el ID del usuario y "similitud" para el valor de similitud correspondiente.
    usuarios_similares = similitudes_usuario.head(max_usuarios).reset_index()
    usuarios_similares.columns = ["usuario_id", "similitud"]
    return usuarios_similares


def calcular_scores_recomendacion(interacciones, usuarios_similares, cursos_usuario):
    # Calcular score final por curso usando score_interes * similitud de usuario
    cursos_similares = interacciones[
        interacciones["usuario_id"].isin(usuarios_similares["usuario_id"])
    ][["usuario_id", "curso_id", "score"]]

    # Merge para combinar cursos de usuarios similares con sus similitudes
    candidatos = cursos_similares.merge(usuarios_similares, on="usuario_id", how="inner")
    # Filtrar solo cursos que el usuario NO ha visto (~ es NOT lógico en Pandas)
    candidatos = candidatos[~candidatos["curso_id"].isin(cursos_usuario)]

    if candidatos.empty:
        return pd.DataFrame(columns=["curso_id", "score_recomendacion"])

    candidatos["score_recomendacion"] = candidatos["score"] * candidatos["similitud"]

    # Agrupar por curso y sumar los scores de recomendación para obtener un score total por curso
    return (
        candidatos.groupby("curso_id", as_index=False)["score_recomendacion"]
        .sum()
    )


def obtener_populares_cluster(interacciones_cluster, cursos_usuario, top_n):
    # Fallback: cursos mejor valorados en el cluster que el usuario no ha visto
    # ~ es el operador NOT lógico en Pandas para negar condiciones
    return (
        interacciones_cluster[~interacciones_cluster["curso_id"].isin(cursos_usuario)]
        .groupby("curso_id")["score"]
        .mean()
        .reset_index()
        .rename(columns={"score": "score_recomendacion"})
        .sort_values(by="score_recomendacion", ascending=False)
        .head(top_n)
    )


def recomendar_cursos(usuario_id, top_n=3):
    # Función principal que genera recomendaciones personalizadas de cursos
    # Estrategia: usar similitud colaborativa dentro del cluster del usuario
    
    # Cargar datos necesarios
    interacciones, cursos, usuarios_clusterizados = cargar_datos_recomendador()
    interacciones = crear_score_interes(interacciones)

    # Obtener cluster y usuarios similares del usuario objetivo
    cluster_usuario, usuarios_mismo_cluster = obtener_usuarios_mismo_cluster(
        usuario_id, usuarios_clusterizados
    )

    # Filtrar interacciones solo del cluster
    interacciones_cluster = interacciones[
        interacciones["usuario_id"].isin(usuarios_mismo_cluster)
    ]

    # Crear matriz usuario-curso
    matriz = crear_matriz_usuario_curso(interacciones_cluster)

    # Validar que el usuario exista en la matriz
    if usuario_id not in matriz.index:
        raise ValueError(f"El usuario {usuario_id} no existe en la matriz de interacciones.")

    # Calcular similitud con otros usuarios del cluster
    similitudes_usuario = calcular_similitud(usuario_id, matriz)
    usuarios_similares = obtener_usuarios_similares(similitudes_usuario.drop(usuario_id), max_usuarios=3)

    # Obtener cursos que ya vio el usuario objetivo
    cursos_usuario = set(
        interacciones[interacciones["usuario_id"] == usuario_id]["curso_id"].tolist()
    )

    # Calcular puntuaciones de recomendación basadas en usuarios similares
    recomendaciones_df = calcular_scores_recomendacion(
        interacciones=interacciones,
        usuarios_similares=usuarios_similares,
        cursos_usuario=cursos_usuario
    )

    # Estrategia fallback: si no hay recomendaciones, usar cursos populares del cluster
    if recomendaciones_df.empty:
        # Obtener cursos populares del cluster que el usuario no ha visto
        populares_cluster = obtener_populares_cluster(interacciones_cluster, cursos_usuario, top_n)

        # Si aún no hay cursos, retornar vacío
        if populares_cluster.empty:
            return pd.DataFrame(), cluster_usuario, usuarios_similares

        # Incorporar información del curso
        recomendaciones_df = populares_cluster.merge(cursos, on="curso_id", how="left")
        return recomendaciones_df, cluster_usuario, usuarios_similares

    # Ordenar por score de recomendación y obtener top-n
    recomendaciones_df = recomendaciones_df.sort_values(
        by="score_recomendacion", ascending=False
    ).head(top_n)

    # Incorporar información del curso (nombre, descripción, etc.)
    # merge sirve para combinar el DataFrame de recomendaciones con el DataFrame de cursos, utilizando "curso_id" como clave. 
    # Esto permite agregar información adicional del curso a las recomendaciones finales.
    recomendaciones_df = recomendaciones_df.merge(cursos, on="curso_id", how="left")

    return recomendaciones_df, cluster_usuario, usuarios_similares


# Ejecutar recomendador si se ejecuta como script principal
if __name__ == "__main__":
    # Usuario para el cual generar recomendaciones
    usuario_objetivo = "U003"

    # Generar recomendaciones
    recomendaciones, cluster_usuario, usuarios_similares = recomendar_cursos(usuario_objetivo, top_n=3)


    print("###################")
    # Mostrar resultados
    print(f"Usuario objetivo: {usuario_objetivo}")
    print(f"Cluster del usuario: {cluster_usuario}")

    print("\nUsuarios más similares:")
    print(usuarios_similares)

    print("\nCursos recomendados:")
    print(recomendaciones)