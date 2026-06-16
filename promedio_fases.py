from __future__ import annotations

import glob
import os

import numpy as np
from scipy import ndimage
from skimage import io
from skimage.registration import phase_cross_correlation
from skimage.transform import downscale_local_mean

from algoritmoReconstruccion import imagen_gris

def cargar_gris_reducida(ruta, paso_previo=2, bloque=4, linealizar_srgb=True):
    img = io.imread(ruta)[::paso_previo, ::paso_previo]
    gris = imagen_gris(img, linealizar_srgb=linealizar_srgb)
    return downscale_local_mean(gris, (bloque, bloque))

def promediar_tomas(rutas, paso_previo=2, bloque=4, corr_min=0.9, upsample=10):
    frames = [cargar_gris_reducida(r, paso_previo, bloque) for r in rutas]
    pila = np.stack(frames, axis=0)

    medias = pila.mean(axis=(1, 2))
    desvs = pila.std(axis=(1, 2))
    m0, s0 = float(medias.mean()), float(desvs.mean())
    pila = (pila - medias[:, None, None]) / desvs[:, None, None] * s0 + m0

    ref = np.median(pila, axis=0)
    registradas, desplazamientos, correlaciones = [], [], []
    for f in pila:
        shift, _, _ = phase_cross_correlation(
            ref, f, upsample_factor=upsample, normalization=None)
        f_reg = ndimage.shift(f, shift, order=3, mode="nearest")
        c = float(np.corrcoef(ref.ravel(), f_reg.ravel())[0, 1])
        registradas.append(f_reg)
        desplazamientos.append(shift)
        correlaciones.append(c)

    correlaciones = np.array(correlaciones)
    usadas = correlaciones >= corr_min
    if not usadas.any():
        usadas = correlaciones == correlaciones.max()
    pila_reg = np.stack([f for f, u in zip(registradas, usadas) if u], axis=0)

    promedio = pila_reg.mean(axis=0)
    desv_pixel = pila_reg.std(axis=0, ddof=1) if pila_reg.shape[0] > 1 else \
        np.zeros_like(promedio)
    n = int(usadas.sum())
    return {
        "promedio": promedio,
        "desv_pixel": desv_pixel,
        "sigma_prom": float(np.median(desv_pixel)) / np.sqrt(n),
        "desplazamientos": np.array(desplazamientos),
        "correlaciones": correlaciones,
        "usadas": usadas,
        "n_total": len(rutas),
    }

def promediar_experimento(carpeta, carpetas_objeto=("f1", "f2", "f3", "f4"),
                          carpetas_referencia=("refe1", "refe2", "refe3", "refe4"),
                          patron="*.JPG", paso_previo=2, bloque=4, corr_min=0.9):
    info = {}

    def _procesar(nombres):
        prom = []
        for nombre in nombres:
            rutas = sorted(glob.glob(os.path.join(carpeta, nombre, patron)))
            if not rutas:
                raise FileNotFoundError(f"sin fotos en {carpeta}/{nombre}")
            r = promediar_tomas(rutas, paso_previo, bloque, corr_min)
            info[nombre] = r
            prom.append(r["promedio"])
        return np.stack(prom, axis=0)

    stack_objeto = _procesar(carpetas_objeto)
    stack_referencia = _procesar(carpetas_referencia)
    return stack_objeto, stack_referencia, info
