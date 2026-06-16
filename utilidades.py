from __future__ import annotations

import numpy as np
from scipy import ndimage

def despike_hampel(h, ventana=5, k=5.0, max_iter=3):
    h = np.asarray(h, float)
    nan = ~np.isfinite(h)
    salida = h.copy()
    removidos = np.zeros(h.shape, bool)
    mediana_global = np.nanmedian(salida)
    for _ in range(max_iter):
        relleno = np.where(np.isfinite(salida) & ~removidos, salida, mediana_global)
        med_local = ndimage.median_filter(relleno, size=ventana)
        residual = relleno - med_local
        validos = np.isfinite(h) & ~removidos
        r = residual[validos]
        sigma = np.median(np.abs(r - np.median(r))) * 1.4826 + 1e-12
        malos = (np.abs(residual) > k * sigma) & validos
        if not malos.any():
            break
        salida[malos] = med_local[malos]
        removidos |= malos
    salida[nan] = np.nan
    return salida, removidos

def _modulacion_ac(stack):
    return 0.5 * np.hypot(stack[3] - stack[1], stack[0] - stack[2])

def mascara_objeto(h, k_mad=6.0, altura_min=None, suelo=None, cierre=2,
                   stack=None, stack_ref=None, k_foto=3.0, alcance_foto=25):
    h = np.asarray(h, float)
    finitos = np.isfinite(h)
    nivel = np.nanmedian(h) if suelo is None else float(suelo)
    mad = np.nanmedian(np.abs(h[finitos] - nivel)) * 1.4826
    umbral = nivel + (k_mad * mad if altura_min is None else 0.0)
    if altura_min is not None:
        umbral = nivel + float(altura_min)

    m = finitos & (h > umbral)

    if stack is not None:
        stack = np.asarray(stack, float)
        if stack.shape[0] != 4 or stack.shape[1:] != h.shape:
            raise ValueError(
                f"stack debe tener forma (4, {h.shape[0]}, {h.shape[1]}); "
                f"se recibio {stack.shape}."
            )
        fondo = finitos & ~ndimage.binary_dilation(m, iterations=25)
        if stack_ref is not None:
            stack_ref = np.asarray(stack_ref, float)
            if stack_ref.shape != stack.shape:
                raise ValueError(
                    f"stack_ref debe tener la misma forma que stack "
                    f"{stack.shape}; se recibio {stack_ref.shape}."
                )
            cociente = _modulacion_ac(stack) / (_modulacion_ac(stack_ref) + 1e-6)
            mediana = np.median(cociente[fondo])
            sigma = np.median(np.abs(cociente[fondo] - mediana)) * 1.4826
            sombra = cociente < mediana - k_foto * sigma
        else:
            promedio = stack.mean(axis=0)
            modulacion = _modulacion_ac(stack)
            sombra = np.zeros(m.shape, bool)
            for img in (promedio, modulacion):
                mediana = np.median(img[fondo])
                sigma = np.median(np.abs(img[fondo] - mediana)) * 1.4826
                sombra |= img < mediana - k_foto * sigma
        union = ndimage.binary_closing(
            m | (sombra & finitos),
            structure=np.ones((3, 3), bool),
            iterations=max(cierre, 1),
        )
        union &= ndimage.binary_dilation(m, iterations=int(alcance_foto))
        m = ndimage.binary_propagation(m, mask=union)

    if cierre:
        m = ndimage.binary_closing(m, structure=np.ones((3, 3), bool),
                                   iterations=cierre)
    m = ndimage.binary_fill_holes(m)
    etiquetas, n = ndimage.label(m)
    if n > 1:
        tam = ndimage.sum(np.ones_like(etiquetas), etiquetas, range(1, n + 1))
        m = etiquetas == (1 + int(np.argmax(tam)))
    return m & finitos

def quitar_fondo(h, **kw):
    m = mascara_objeto(h, **kw)
    return np.where(m, h, np.nan), m

def malla_objeto_3d(z, x_cm, y_cm, mascara, margen=2):
    filas, columnas = np.where(mascara)
    sy = slice(max(filas.min() - margen, 0), min(filas.max() + margen + 1, z.shape[0]))
    sx = slice(max(columnas.min() - margen, 0), min(columnas.max() + margen + 1, z.shape[1]))
    z_sel = np.asarray(z, float)[sy, sx]
    m_sel = mascara[sy, sx] & np.isfinite(z_sel)
    xx, yy = np.meshgrid(np.asarray(x_cm)[sx], np.asarray(y_cm)[sy])

    vid = np.arange(z_sel.size).reshape(z_sel.shape)
    celdas = (m_sel[:-1, :-1] & m_sel[1:, :-1] & m_sel[:-1, 1:] & m_sel[1:, 1:])
    r, c = np.where(celdas)
    i = np.concatenate([vid[r, c], vid[r + 1, c]])
    j = np.concatenate([vid[r + 1, c], vid[r + 1, c + 1]])
    k = np.concatenate([vid[r, c + 1], vid[r, c + 1]])
    z_plano = np.where(np.isfinite(z_sel), z_sel, 0.0)
    return {"x": xx.ravel(), "y": yy.ravel(), "z": z_plano.ravel(),
            "i": i, "j": j, "k": k}
