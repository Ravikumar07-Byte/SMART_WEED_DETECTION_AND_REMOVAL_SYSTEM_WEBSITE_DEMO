from ultralytics import YOLO
import cv2

model = YOLO("model/Combined_Dataset_Yolov8_best.pt")

def detect_image(image_path, output_path):
    results = model(image_path)[0]

    boxes = results.boxes
    names = results.names

    weed_detected = False
    detections = []

    for box in boxes:
        cls_id = int(box.cls[0])
        label = names[cls_id]

        x1, y1, x2, y2 = map(int, box.xyxy[0])

        detections.append({
            "label": label,
            "coords": (x1, y1, x2, y2),
            "width": x2 - x1,
            "height": y2 - y1
        })

        if label.lower() == "weed":
            weed_detected = True

    # Draw result image
    result_img = results.plot()
    cv2.imwrite(output_path, result_img)

    return weed_detected, detections