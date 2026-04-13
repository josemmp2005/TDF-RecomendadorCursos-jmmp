# =============================================================================
# Módulo de Preprocesamiento - Preparación de Datos de Usuarios
# =============================================================================
# Este módulo procesa y agrega datos de usuarios e interacciones
# para crear una tabla de características de usuario para el clustering.
# =============================================================================

import pandas as pd

ruta_usuarios = "data/usuarios.csv"
ruta_interacciones = "data/interacciones.csv"

def construir_tabla_usuarios(ruta_usuarios, ruta_interacciones):
    # Construir tabla de usuarios con características agregadas de sus interacciones
    # Cargar datos de usuarios e interacciones desde archivos CSV
    usuarios = pd.read_csv(ruta_usuarios)
    interacciones = pd.read_csv(ruta_interacciones)

    # Agregar estadísticas de interacciones por usuario
    # .agg() sirve para aplicar funciones de agregación (count, sum, mean, etc.) a cada grupo
    tabla_usuarios = interacciones.groupby("usuario_id").agg(
        num_cursos_vistos=("curso_id", "count"),  # Total de cursos vistos
        num_cursos_completados=("completado", "sum"),  # Cursos completados
        progreso_medio=("progreso", "mean"),  # Progreso promedio
        valoracion_media=("valoracion_usuario", "mean")  # Valoración promedio
    ).reset_index()

    # Incorporar datos demográficos de usuarios
    # .merge() sirve para combinar dos DataFrames según una columna común (similar a JOIN en SQL)
    tabla_usuarios = tabla_usuarios.merge(
        usuarios[["usuario_id", "frecuencia_acceso_semanal", "tiempo_medio_sesion"]],
        on="usuario_id",
        how="left"
    )

    # Calcular porcentaje de finalización de cursos
    tabla_usuarios["porcentaje_finalizacion"] = (
        tabla_usuarios["num_cursos_completados"] / tabla_usuarios["num_cursos_vistos"]
    )

    return tabla_usuarios


# Ejecutar preprocesamiento si se ejecuta como script principal
if __name__ == "__main__":
    # Construir y mostrar tabla de usuarios
    tabla = construir_tabla_usuarios(ruta_usuarios, ruta_interacciones)
    print(tabla)