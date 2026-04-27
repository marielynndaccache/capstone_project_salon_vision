# Salon Vision Model

Python scripts for local YOLOv8 inference and saving detection/service results to the Salon Vision MySQL database.

## Stack

- Python 3.10+
- pip
- MySQL
- YOLO (Ultralytics)
- OpenCV

## 1) Create virtual environment

### PowerShell (Windows)

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

### macOS/Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
```

## 2) Install dependencies

```bash
pip install -r requirements.txt
pip install ultralytics opencv-python
```

`ultralytics` and `opencv-python` are required by the inference script.

## 3) Configure database environment

The scripts read DB credentials from `.env`:

```env
MYSQL_HOST=127.0.0.1
MYSQL_PORT=3306
MYSQL_USER=root
MYSQL_PASSWORD=
MYSQL_DATABASE=salon_vision
```

## 4) Optional DB schema update for extended columns

```bash
# Run this SQL once in MySQL/phpMyAdmin:
sql/extend_model_results.sql
```

If not applied, scripts can still insert minimal rows.

## 5) Verify database connectivity

Use your MySQL client (phpMyAdmin, MySQL Workbench, or `mysql` CLI) to confirm the database exists and credentials in `.env` work. You can also run `python insert_row.py --service-id <id> --minimal` once you have a valid `services.id`.

## 6) Run YOLO inference

```bash
python run_yolov8_local.py --model best.pt --source 0 --show
```

Common options:

- `--source 0` webcam, or pass an image/video path
- `--save` save outputs to `runs/detect`
- `--both-models` compare `best.pt` and `yolov8s.pt`
- `--min-service-seconds 3.0` threshold for confirmed service save

## Insert one row manually

```bash
python insert_row.py --service-id 1
python insert_row.py --service-id 1 --label haircut --confidence 0.9 --image "C:/a.jpg"
python insert_row.py --service-id 1 --minimal
```
