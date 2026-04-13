# =============================================================================
# Módulo de Clustering - K-Means para Segmentación de Usuarios
# =============================================================================
# Este módulo prepara los datos de usuarios y entrena un modelo K-Means
# para segmentar usuarios en clusters basados en su comportamiento.
# =============================================================================

import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

from preprocesado import construir_tabla_usuarios

ruta_usuarios = "data/usuarios.csv"
ruta_interacciones = "data/interacciones.csv"


def preparar_datos_clustering():
    # Construir tabla de usuarios con características agregadas
    # y normalizar los datos para el modelo de clustering
    # Obtener tabla de usuarios con características calculadas
    tabla_usuarios = construir_tabla_usuarios(ruta_usuarios, ruta_interacciones)

    # Características numéricas utilizadas para el clustering
    columnas_modelo = [
        "num_cursos_vistos",
        "num_cursos_completados",
        "progreso_medio",
        "valoracion_media",
        "frecuencia_acceso_semanal",
        "tiempo_medio_sesion",
        "porcentaje_finalizacion"
    ]

    # Extraer las características de la tabla
    X = tabla_usuarios[columnas_modelo]

    # Normalizar los datos para mejorar el rendimiento del K-Means
    scaler = StandardScaler()
    # .fit_transform() ajusta los datos y luego los transforma
    X_scaled = scaler.fit_transform(X)

    return tabla_usuarios, X_scaled, columnas_modelo, scaler


def probar_kmeans(X_scaled, k_min=2, k_max=5):
    # Probar diferentes números de clusters y calcular métrica Silhouette
    # para determinar el número óptimo de clusters
    resultados = []

    for k in range(k_min, k_max + 1):
        # Entrenar modelo K-Means con k clusters, 42 es la semilla para reproducibilidad, n_init=10 para estabilidad
        modelo = KMeans(n_clusters=k, random_state=42, n_init=10)
        # .fit_predict() ajusta el modelo y asigna etiquetas de cluster a cada muestra
        etiquetas = modelo.fit_predict(X_scaled)
        
        # Calcular coeficiente Silhouette (métrica de calidad del clustering)
        silhouette = silhouette_score(X_scaled, etiquetas)

        # Guardar resultados
        resultados.append({
            "k": k,
            "silhouette": round(silhouette, 4)
        })

    # Devolver resultados como DataFrame para mejor visualización
    return pd.DataFrame(resultados)


def entrenar_kmeans_final(X_scaled, tabla_usuarios, k):
    # Entrenar modelo K-Means final con el número óptimo de clusters
    modelo = KMeans(n_clusters=k, random_state=42, n_init=10)
    tabla_usuarios = tabla_usuarios.copy()
    
    # Asignar cluster a cada usuario
    # .fit_predict() ajusta el modelo y asigna etiquetas de cluster a cada muestra
    tabla_usuarios["cluster"] = modelo.fit_predict(X_scaled)
    
    return modelo, tabla_usuarios


# Ejecutar el flujo de clustering si se ejecuta como script principal
if __name__ == "__main__":
    # Preparar datos para clustering
    tabla_usuarios, X_scaled, columnas_modelo, scaler = preparar_datos_clustering()

    # Probar diferentes números de clusters y evaluar con Silhouette
    resultados = probar_kmeans(X_scaled, k_min=2, k_max=5)
    print("Resultados de Silhouette por número de clusters:")
    print(resultados)

    # Seleccionar el número óptimo de clusters
    # .loc[] se usa para acceder a filas/columnas por etiquetas, .idxmax() devuelve el índice del valor máximo
    mejor_k = resultados.loc[resultados["silhouette"].idxmax(), "k"]
    print(f"\nMejor número de clusters según Silhouette: {mejor_k}")

    # Entrenar modelo final con el mejor k
    modelo_final, tabla_clusterizada = entrenar_kmeans_final(X_scaled, tabla_usuarios, mejor_k)

    print("\nTabla final con clusters:")
    print(tabla_clusterizada)

    # Guardar resultados en archivos CSV
    tabla_clusterizada.to_csv("data/usuarios_clusterizados.csv", index=False)
    resultados.to_csv("data/resultados_silhouette.csv", index=False)

    print("\nArchivos guardados:")
    print("- data/usuarios_clusterizados.csv")
    print("- data/resultados_silhouette.csv")