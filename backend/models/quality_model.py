"""
quality_model.py - Multi-Feature Orange Quality Grading (AGMARK standard)
"""
import numpy as np, io, base64, json, random
from PIL import Image, ImageFilter


def _extract_orange_mask(arr):
    r, g, b = arr[:,:,0], arr[:,:,1], arr[:,:,2]
    return (r > 150) & (g > 80) & (g < 200) & (b < 120) & (r > g) & (r > b)


def _analyze_image(img):
    img  = img.resize((224, 224)).convert("RGB")
    arr  = np.array(img, dtype=np.float32)
    r, g, b = arr[:,:,0], arr[:,:,1], arr[:,:,2]
    max_c = np.maximum(np.maximum(r,g),b)
    min_c = np.minimum(np.minimum(r,g),b)
    delta = max_c - min_c + 1e-6

    saturation    = float(np.mean(delta / (max_c + 1e-6)))
    hue           = np.zeros_like(r)
    mask_r        = (max_c == r)
    hue[mask_r]   = 60 * (((g - b) / delta)[mask_r] % 6)
    mean_hue      = float(np.mean(hue[mask_r])) if mask_r.sum() > 0 else 0.0
    brightness    = float(np.mean(max_c) / 255.0)

    orange_mask   = _extract_orange_mask(arr)
    orange_cov    = float(orange_mask.sum()) / (224 * 224)

    if orange_mask.sum() > 100:
        color_std = float((np.std(r[orange_mask]) + np.std(g[orange_mask])) / 2)
    else:
        color_std = float(np.std(r) + np.std(g)) / 2
    uniformity = max(0.0, 1.0 - color_std / 80.0)

    gray_small = np.array(img.convert("L").resize((56,56)), dtype=np.float32)
    patch_vars = [float(np.var(gray_small[i:i+7, j:j+7])) for i in range(0,49,7) for j in range(0,49,7)]
    texture_score = float(np.mean(patch_vars))
    texture_uni   = max(0.0, 1.0 - texture_score / 1000.0)

    edge_arr    = np.array(img.convert("L").filter(ImageFilter.FIND_EDGES), dtype=np.float32)
    edge_density= float(np.mean(edge_arr) / 255.0)

    hue_rip  = max(0.0, 1.0 - abs(mean_hue - 27.0) / 25.0)
    br_rip   = max(0.0, 1.0 - abs(brightness - 0.625) / 0.30)
    rip_idx  = hue_rip * 0.6 + br_rip * 0.4

    color_s   = min(100.0, (hue_rip*0.35 + saturation/0.6*0.35 + br_rip*0.30) * 100)
    surface_s = min(100.0, (texture_uni*0.5 + (1.0-edge_density)*0.5) * 100)
    uniform_s = min(100.0, uniformity * 100)
    cov_s     = min(100.0, orange_cov * 120)

    return {"hue": round(mean_hue,2), "saturation": round(saturation,4),
            "brightness": round(brightness,4), "texture_variance": round(texture_score,2),
            "edge_density": round(edge_density,4), "orange_coverage": round(orange_cov,3),
            "uniformity": round(uniformity,3), "ripeness_index": round(rip_idx,3),
            "color_score": round(color_s,1), "surface_score": round(surface_s,1),
            "uniformity_score": round(uniform_s,1), "coverage_score": round(cov_s,1)}


def _grade_features(features):
    cs = features.get("color_score",50.0)
    ss = features.get("surface_score",50.0)
    us = features.get("uniformity_score",50.0)
    vs = features.get("coverage_score",70.0)
    score = min(100.0, max(0.0, cs*0.40 + ss*0.30 + us*0.20 + vs*0.10))
    if score >= 65:
        grade,label = "A","Premium Quality"
        desc  = "Uniform orange colour, smooth skin, ideal ripeness. Meets AGMARK Extra Grade. Suitable for export and premium retail."
        color = "#16a34a"
    elif score >= 42:
        grade,label = "B","Standard Quality"
        desc  = "Acceptable colour with minor surface variation. Meets AGMARK Grade-I. Suitable for domestic retail."
        color = "#d97706"
    else:
        grade,label = "C","Below Standard"
        desc  = "Uneven colour, surface blemishes, or suboptimal ripeness. Best for juice processing."
        color = "#dc2626"
    centers = {"A":80,"B":53,"C":25}
    confidence = min(0.96, 0.60 + (1.0 - abs(score - centers[grade]) / 50.0)*0.36)
    return {"grade":grade,"label":label,"description":desc,"confidence":round(confidence,3),
            "score":round(score,1),"color":color,
            "features":{"color_score":round(cs,1),"surface_score":round(ss,1),
                        "uniformity_score":round(us,1),"coverage_score":round(vs,1)}}


def grade_image(img_input):
    try:
        if isinstance(img_input, Image.Image): img = img_input
        elif isinstance(img_input, bytes): img = Image.open(io.BytesIO(img_input))
        elif isinstance(img_input, str):
            img = Image.open(io.BytesIO(base64.b64decode(img_input.split(",")[-1])))
        else: raise ValueError("Unsupported input type")
        features = _analyze_image(img)
        result   = _grade_features(features)
        result["raw_features"] = features
        return result
    except Exception as e:
        return {"error": str(e), "grade":"N/A","confidence":0.0}


def grade_demo():
    scenarios = [
        {"color_score":85.0,"surface_score":80.0,"uniformity_score":82.0,"coverage_score":90.0,
         "hue":26.0,"saturation":0.58,"brightness":0.63,"texture_variance":80,"edge_density":0.06,
         "orange_coverage":0.88,"uniformity":0.82,"ripeness_index":0.88},
        {"color_score":58.0,"surface_score":55.0,"uniformity_score":61.0,"coverage_score":74.0,
         "hue":32.0,"saturation":0.44,"brightness":0.58,"texture_variance":250,"edge_density":0.11,
         "orange_coverage":0.74,"uniformity":0.61,"ripeness_index":0.72},
        {"color_score":32.0,"surface_score":28.0,"uniformity_score":38.0,"coverage_score":52.0,
         "hue":18.0,"saturation":0.30,"brightness":0.45,"texture_variance":520,"edge_density":0.19,
         "orange_coverage":0.52,"uniformity":0.38,"ripeness_index":0.45},
    ]
    feat = dict(random.choice(scenarios))
    for k in ["color_score","surface_score","uniformity_score","coverage_score"]:
        feat[k] = round(max(0, min(100, feat[k]+random.uniform(-6,6))), 1)
    result = _grade_features(feat)
    result["raw_features"] = feat
    return result
