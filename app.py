import time
import tempfile
import cv2
import numpy as np
import tensorflow as tf
from skimage.morphology import skeletonize
import gradio as gr

IMG_SIZE = 384
interpreter = tf.lite.Interpreter(model_path="models/edge_unet_fp16.tflite")
interpreter.allocate_tensors()
in_details = interpreter.get_input_details()[0]
out_details = interpreter.get_output_details()[0]

def apply_clahe_rgb(img_bgr):
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l_enh = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8)).apply(l)
    return cv2.cvtColor(cv2.merge((l_enh, a, b)), cv2.COLOR_LAB2RGB)

def quantify_crack_geometry(binary_mask):
    mask_u8 = (binary_mask > 0).astype(np.uint8)
    crack_pixels = int(np.sum(mask_u8))
    area_pct = (crack_pixels / mask_u8.size) * 100.0
    if crack_pixels < 20:
        return {"status": "HEALTHY / SAFE", "length_px": 0, "max_width_px": 0.0,
                "mean_width_px": 0.0, "area_pct": round(area_pct, 3), "skeleton": np.zeros_like(mask_u8)}
    dist_transform = cv2.distanceTransform(mask_u8, cv2.DIST_L2, 5)
    skel = skeletonize(mask_u8 > 0).astype(np.uint8)
    widths = dist_transform[skel > 0] * 2.0
    max_w = float(np.max(widths)) if len(widths) > 0 else 0.0
    mean_w = float(np.mean(widths)) if len(widths) > 0 else 0.0
    if max_w < 5.0:
        status = "MINOR HAIRLINE CRACK (Monitor)"
    elif max_w <= 14.0:
        status = "MODERATE STRUCTURAL FAULT (Maintenance)"
    else:
        status = "CRITICAL STRUCTURAL HAZARD (Urgent)"
    return {"status": status, "length_px": int(np.sum(skel)), "max_width_px": round(max_w, 2),
            "mean_width_px": round(mean_w, 2), "area_pct": round(area_pct, 3), "skeleton": skel}

def analyze_frame_bgr(frame_bgr, threshold=0.5):
    orig_h, orig_w = frame_bgr.shape[:2]
    resized_bgr = cv2.resize(frame_bgr, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
    enhanced_rgb = apply_clahe_rgb(resized_bgr).astype(np.float32) / 255.0
    t0 = time.perf_counter()
    interpreter.set_tensor(in_details["index"], np.expand_dims(enhanced_rgb, axis=0))
    interpreter.invoke()
    pred_mask = interpreter.get_tensor(out_details["index"])[0, :, :, 0]
    lat = (time.perf_counter() - t0) * 1000.0
    binary_mask = (pred_mask > threshold).astype(np.uint8)
    m = quantify_crack_geometry(binary_mask)
    overlay = cv2.cvtColor(resized_bgr, cv2.COLOR_BGR2RGB).copy()
    overlay[binary_mask > 0] = [0, 230, 110]
    overlay[m["skeleton"] > 0] = [255, 30, 30]
    return cv2.resize(overlay, (orig_w, orig_h), interpolation=cv2.INTER_NEAREST), m, lat

def inspect_image(input_img, threshold):
    if input_img is None:
        return None, "Please upload an image."
    overlay_rgb, m, lat = analyze_frame_bgr(cv2.cvtColor(input_img, cv2.COLOR_RGB2BGR), threshold)
    report = (f"### Structural Inspection Report\n- **Status:** `{m['status']}`\n"
              f"- **Length:** `{m['length_px']} px` | **Max Width:** `{m['max_width_px']} px`\n"
              f"- **Damaged Area:** `{m['area_pct']}%` | **Latency:** `{lat:.2f} ms` (`{1000/lat:.1f} FPS`)")
    return overlay_rgb, report

def inspect_video(video_path, threshold):
    if video_path is None:
        return None, "Please upload an .mp4 video."
    cap = cv2.VideoCapture(video_path)
    fps_in = cap.get(cv2.CAP_PROP_FPS) or 24.0
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out_tmp = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False).name
    writer = cv2.VideoWriter(out_tmp, cv2.VideoWriter_fourcc(*"mp4v"), fps_in, (w, h))
    max_w, worst_status, frames = 0.0, "HEALTHY / SAFE", 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        overlay_rgb, m, _ = analyze_frame_bgr(frame, threshold)
        overlay_bgr = cv2.cvtColor(overlay_rgb, cv2.COLOR_RGB2BGR)
        cv2.putText(overlay_bgr, f"{m['status']} | MaxW: {m['max_width_px']}px",
                    (15, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        writer.write(overlay_bgr)
        if m["max_width_px"] > max_w:
            max_w, worst_status = m["max_width_px"], m["status"]
        frames += 1
    cap.release()
    writer.release()
    return out_tmp, f"### Video Summary ({frames} Frames)\n- **Worst Grade:** `{worst_status}`\n- **Peak Width:** `{max_w} px`"

with gr.Blocks(title="AI Structural Fault Inspection Portal") as demo:
    gr.Markdown("# 🏗️ Edge AI Structural Crack Detection & Quantification Portal")
    with gr.Tab("📷 Image Inspection"):
        with gr.Row():
            img_in = gr.Image(type="numpy", label="Upload Structure Photo")
            img_out = gr.Image(type="numpy", label="AI Crack Mask (Green) & Skeleton (Red)")
        t_img = gr.Slider(0.1, 0.9, value=0.5, step=0.05, label="Confidence Threshold")
        gr.Button("Analyze Image", variant="primary").click(inspect_image, [img_in, t_img], [img_out, rep_img := gr.Markdown()])
    with gr.Tab("🎥 Video Inspection"):
        with gr.Row():
            vid_in = gr.Video(label="Upload Inspection Video (.mp4)")
            vid_out = gr.Video(label="Annotated Diagnostic Video")
        t_vid = gr.Slider(0.1, 0.9, value=0.5, step=0.05, label="Confidence Threshold")
        gr.Button("Analyze Video", variant="primary").click(inspect_video, [vid_in, t_vid], [vid_out, rep_vid := gr.Markdown()])

if __name__ == "__main__":
    demo.launch()
