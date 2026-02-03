# Object-Tracking-Anything---OTA_BD
Tracking object via video using AI Model

# OTA_BD - Object Tracking Anything (Vietnam Traffic Context)

Dự án **OTA_BD** tập trung nghiên cứu và thử nghiệm các giải pháp **Multiple Object Tracking (MOT)** áp dụng cho bối cảnh giao thông Việt Nam (xe máy dày đặc, chuyển động hỗn loạn, che khuất nhiều). Dự án được lấy cảm hứng từ các nghiên cứu CVPR 2025 (như MOTIP) và bắt đầu với các baseline mạnh mẽ trong công nghiệp như YOLO.

## 🚀 Các Phương Án Thử Nghiệm (Experiment Plan)

Dự án được chia thành các giai đoạn thử nghiệm (Methods) để so sánh hiệu quả:

### ✅ Method A: Baseline (Hoàn thành)
- **Mô hình Detection:** YOLOv11 Small (`yolo11s.pt`) - Pre-trained trên COCO.
- **Thuật toán Tracking:** ByteTrack (Tracking-by-Detection).
- **Mục tiêu:** Thiết lập pipeline cơ bản, đo đạc hiệu năng trên GPU RTX 4060, xuất dữ liệu thô (CSV/JSON).
- **Đánh giá sơ bộ:** Tốc độ inference cao (~Real-time), tuy nhiên ID dễ bị switch khi các xe máy tạt đầu hoặc che khuất nhau quá lâu.

### 📝 Method B: Fine-tuning (Dự kiến)
- **Mục tiêu:** Cải thiện độ chính xác nhận diện các lớp phương tiện đặc thù VN (xe máy, xe ba gác, xe buýt).
- **Dữ liệu:** Train lại YOLOv11 trên dataset VisDrone hoặc AIC Challenge (Vietnam Traffic).
- **Kỳ vọng:** Giảm thiểu việc nhận diện nhầm (Confusion) giữa xe đạp/xe máy hoặc người đi bộ/xe máy.

### 📝 Method C: End-to-End Exploration (Dự kiến)
- **Mục tiêu:** Thử nghiệm các kiến trúc End-to-End (như MOTIP hoặc Transformer-based trackers).
- **So sánh:** Đánh giá khả năng giữ ID (Association Accuracy) so với Method A trong các tình huống tắc đường nặng.

---

## 🛠️ Cài Đặt Môi Trường (Installation)

Dự án yêu cầu **Python 3.10+** và **GPU NVIDIA** để đạt hiệu suất tốt nhất.

### 1. Clone Repository
```bash
git clone [https://github.com/BAoD1nH/Object-Tracking-Anything---OTA_BD.git](https://github.com/BAoD1nH/Object-Tracking-Anything---OTA_BD.git) --recursive
cd Object-Tracking-Anything---OTA_BD
```
### 2. Setup conda
```bash
# Tạo môi trường
conda create -n ota_env python=3.10 -y

# Kích hoạt môi trường
conda activate ota_env
```
### 3. Install dependencies
```bash
# Cài PyTorch (Bản hỗ trợ CUDA 12.1 - Tương thích tốt với RTX 30/40 series)
pip3 install torch torchvision torchaudio --index-url [https://download.pytorch.org/whl/cu121](https://download.pytorch.org/whl/cu121)

# Cài đặt Ultralytics YOLO và các công cụ xử lý dữ liệu
pip install ultralytics opencv-python pandas yt-dlp
```

### 4. Pipeline running (YOLOv11)
```bash
python run_tracker.py
```