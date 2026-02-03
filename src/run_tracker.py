import cv2
import pandas as pd
from ultralytics import YOLO
import os
import torch

# ================= CẤU HÌNH (SETUP) =================
# Đường dẫn video input (Bạn sửa tên file tại đây)
VIDEO_PATH = "../data/test/traffic_test.mp4" 

# Tên Model (Dùng bản Small cho nhanh, máy 4060 cân tốt)
MODEL_NAME = "yolo11s.pt"

# Thư mục chứa kết quả
OUTPUT_DIR = "../output/ota_yolov11_bytetrack"

# Các class ID trong COCO dataset liên quan đến giao thông VN
# 0: person, 1: bicycle, 2: car, 3: motorcycle, 5: bus, 7: truck
TARGET_CLASSES = [0, 1, 2, 3, 5, 7] 

# Ngưỡng tin cậy (Chỉ lấy box có độ tự tin > 30%)
CONF_THRESHOLD = 0.3 
# ====================================================

def main():
    # 0. Kiểm tra GPU lần cuối
    device = 0 if torch.cuda.is_available() else 'cpu'
    print(f"🚀 Đang chạy trên: {torch.cuda.get_device_name(0) if device == 0 else 'CPU'}")

    # 1. Tạo thư mục output
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    video_name = os.path.splitext(os.path.basename(VIDEO_PATH))[0]
    output_video_path = os.path.join(OUTPUT_DIR, f"{video_name}_tracked.mp4")
    output_csv_path = os.path.join(OUTPUT_DIR, f"{video_name}_metrics.csv")

    # 2. Load Model
    print(f"📥 Đang tải model {MODEL_NAME}...")
    model = YOLO(MODEL_NAME)

    # 3. Mở Video Input
    cap = cv2.VideoCapture(VIDEO_PATH)
    if not cap.isOpened():
        print(f"❌ LỖI: Không tìm thấy file video tại '{VIDEO_PATH}'")
        return

    # Lấy thông số video để thiết lập Video Writer
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    
    # Khởi tạo Video Writer để lưu video kết quả
    # 'mp4v' là codec phổ biến cho mp4
    out = cv2.VideoWriter(output_video_path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))

    # List để lưu dữ liệu Metrics
    metrics_data = []

    print("▶️ Bắt đầu xử lý... (Nhấn Ctrl+C để dừng đột ngột)")
    frame_count = 0

    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            break
        
        frame_count += 1

        # ================= TRACKING CORE =================
        # persist=True: BẮT BUỘC để giữ ID liên tục giữa các frame
        # tracker="bytetrack.yaml": Thuật toán tracking tốt cho xe cộ
        results = model.track(
            frame, 
            persist=True, 
            conf=CONF_THRESHOLD, 
            classes=TARGET_CLASSES,
            tracker="bytetrack.yaml",
            device=device,
            verbose=False # Tắt log rác trong terminal
        )
        # =================================================

        # Xử lý kết quả trả về
        if results[0].boxes.id is not None:
            # Lấy data từ GPU về CPU để xử lý
            boxes = results[0].boxes.xyxy.cpu().numpy()
            track_ids = results[0].boxes.id.int().cpu().tolist()
            clss = results[0].boxes.cls.int().cpu().tolist()
            confs = results[0].boxes.conf.cpu().tolist()

            # Vẽ bounding box & ID lên frame
            annotated_frame = results[0].plot()

            # Lưu thông tin vào list metrics
            for box, track_id, cls, conf in zip(boxes, track_ids, clss, confs):
                class_name = model.names[cls]
                metrics_data.append({
                    "Frame": frame_count,
                    "Track_ID": track_id,
                    "Class": class_name,
                    "Confidence": round(conf, 2),
                    "Box_x1": round(box[0], 2),
                    "Box_y1": round(box[1], 2),
                    "Box_x2": round(box[2], 2),
                    "Box_y2": round(box[3], 2)
                })
        else:
            # Nếu không detect được gì thì giữ nguyên frame gốc
            annotated_frame = frame

        # Ghi frame vào video output
        out.write(annotated_frame)

        # In tiến độ (mỗi 50 frame)
        if frame_count % 50 == 0:
            print(f"⏳ Đang xử lý Frame {frame_count}...")

    # 4. Dọn dẹp & Xuất file
    cap.release()
    out.release()
    cv2.destroyAllWindows()

    print("💾 Đang xuất file CSV metrics...")
    df = pd.DataFrame(metrics_data)
    if not df.empty:
        df.to_csv(output_csv_path, index=False)
        print(f"✅ HOÀN TẤT! Đã xử lý {frame_count} frames.")
        print(f"   📂 Video Output: {output_video_path}")
        print(f"   📊 Metrics File: {output_csv_path}")
        
        # Thống kê nhanh
        print("\n--- THỐNG KÊ NHANH ---")
        print(f"Tổng số đối tượng (Unique IDs): {df['Track_ID'].nunique()}")
        print("Chi tiết:")
        print(df.groupby('Class')['Track_ID'].nunique())
    else:
        print("⚠️ Cảnh báo: Không detect được đối tượng nào (Video quá tối hoặc sai class?)")

if __name__ == "__main__":
    main()