import cv2
import pandas as pd
import json
from ultralytics import YOLO
import os
import torch

# ================= CẤU HÌNH (SETUP) =================
VIDEO_PATH = "../data/test/traffic_test.mp4" 
MODEL_NAME = "yolo11s.pt"
OUTPUT_DIR = "../output/ota_yolov11_bytetrack"

# 0: person, 1: bicycle, 2: car, 3: motorcycle, 5: bus, 7: truck
TARGET_CLASSES = [0, 1, 2, 3, 5, 7] 
CONF_THRESHOLD = 0.3 
# ====================================================

def main():
    # 0. Kiểm tra thiết bị
    device = 0 if torch.cuda.is_available() else 'cpu'
    print(f"🚀 Device: {torch.cuda.get_device_name(0) if device == 0 else 'CPU'}")

    # 1. Tạo đường dẫn output
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    video_name = os.path.splitext(os.path.basename(VIDEO_PATH))[0]
    
    # Định nghĩa tên các file output
    out_video = os.path.join(OUTPUT_DIR, f"{video_name}_tracked.mp4")
    out_csv = os.path.join(OUTPUT_DIR, f"{video_name}_metrics.csv")
    out_json = os.path.join(OUTPUT_DIR, f"{video_name}_metrics.json") # File JSON mới

    # 2. Load Model
    print(f"📥 Loading {MODEL_NAME}...")
    model = YOLO(MODEL_NAME)

    # 3. Mở Video
    cap = cv2.VideoCapture(VIDEO_PATH)
    if not cap.isOpened():
        print(f"❌ Error: Không thể mở {VIDEO_PATH}")
        return

    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    out = cv2.VideoWriter(out_video, cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))

    # Cấu trúc dữ liệu cho CSV và JSON
    csv_data = [] 
    json_data = {
        "video_info": {
            "name": video_name,
            "width": w,
            "height": h,
            "fps": fps,
            "total_frames": total_frames
        },
        "frames": [] # Sẽ chứa danh sách các frame và object bên trong
    }

    print("▶️ Processing...")
    frame_count = 0

    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            break
        
        frame_count += 1
        
        # --- TRACKING ---
        results = model.track(
            frame, 
            persist=True, 
            conf=CONF_THRESHOLD, 
            classes=TARGET_CLASSES,
            tracker="bytetrack.yaml",
            device=device,
            verbose=False
        )
        
        # Tạo object chứa info của frame hiện tại cho JSON
        current_frame_info = {
            "frame_id": frame_count,
            "objects": []
        }

        if results[0].boxes.id is not None:
            boxes = results[0].boxes.xyxy.cpu().numpy()
            track_ids = results[0].boxes.id.int().cpu().tolist()
            clss = results[0].boxes.cls.int().cpu().tolist()
            confs = results[0].boxes.conf.cpu().tolist()

            annotated_frame = results[0].plot()

            # Lưu thông tin vào list metrics
            for box, track_id, cls, conf in zip(boxes, track_ids, clss, confs):
                class_name = model.names[cls]
                
                # --- FIX: Ép kiểu sang float chuẩn của Python trước khi làm tròn ---
                x1, y1, x2, y2 = [round(float(val), 2) for val in box]
                conf_score = round(float(conf), 4)
                # -----------------------------------------------------------------

                # 1. Đẩy vào CSV List (Dạng phẳng)
                csv_data.append({
                    "Frame": frame_count,
                    "Track_ID": int(track_id), # Ép kiểu int cho chắc
                    "Class": class_name,
                    "Conf": conf_score,
                    "x1": x1, "y1": y1, "x2": x2, "y2": y2
                })

                # 2. Đẩy vào JSON Object (Dạng phân cấp)
                current_frame_info["objects"].append({
                    "track_id": int(track_id), # Ép kiểu int cho chắc
                    "class": class_name,
                    "confidence": conf_score,
                    "box": {"x1": x1, "y1": y1, "x2": x2, "y2": y2}
                })
        else:
            annotated_frame = frame
        
        # Lưu frame info vào danh sách tổng của JSON
        json_data["frames"].append(current_frame_info)

        out.write(annotated_frame)

        if frame_count % 50 == 0:
            print(f"⏳ Frame {frame_count}/{total_frames}")

    # 4. Lưu file
    cap.release()
    out.release()
    cv2.destroyAllWindows()

    # Save CSV
    print("💾 Saving CSV...")
    pd.DataFrame(csv_data).to_csv(out_csv, index=False)

    # Save JSON
    print("💾 Saving JSON...")
    with open(out_json, 'w', encoding='utf-8') as f:
        json.dump(json_data, f, indent=4) # indent=4 để format đẹp, dễ đọc

    print("✅ DONE!")
    print(f"   📂 JSON Output: {out_json}")

if __name__ == "__main__":
    main()