import cv2
import numpy as np
import requests
from ultralytics import YOLO


def download_image(url):
    """Скачивание изображения из интернета"""
    response = requests.get(url)
    if response.status_code != 200:
        raise Exception("Не удалось скачать изображение.")

    image_array = np.asarray(bytearray(response.content), dtype=np.uint8)
    image = cv2.imdecode(image_array, cv2.IMREAD_COLOR)

    if image is None:
        raise Exception("Не удалось открыть изображение.")

    return image


def detect_objects(model, image, target_classes, min_confidence=0.4):
    """Поиск объектов на изображении"""
    results = model(image)
    detections = []

    for result in results:
        for box in result.boxes:
            cls = int(box.cls[0])
            conf = float(box.conf[0])

            if cls in target_classes and conf >= min_confidence:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                label = model.names[cls]
                detections.append((x1, y1, x2, y2, label, conf))

    return detections


def draw_detections(image, detections):
    """Рисование зелёных прямоугольников"""
    for x1, y1, x2, y2, label, conf in detections:
        text = f"{label} {conf:.2f}"

        # зелёный прямоугольник
        cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)

        # подпись тоже зелёным
        cv2.putText(
            image,
            text,
            (x1, max(y1 - 10, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2
        )

    return image


def main():
    # Изображение из интернета
    image_url = "https://ultralytics.com/images/bus.jpg"

    print("Скачивание изображения...")
    image = download_image(image_url)

    print("Загрузка нейронных сетей...")
    # Нейронная сеть №1
    model1 = YOLO("yolov8n.pt")

    # Нейронная сеть №2
    model2 = YOLO("yolov8s.pt")

    # Классы COCO:
    # 0 = person
    # 2 = car
    # 5 = bus

    print("Поиск людей первой нейронной сетью...")
    detections1 = detect_objects(model1, image.copy(), target_classes=[0], min_confidence=0.4)

    print("Поиск автомобилей и автобусов второй нейронной сетью...")
    detections2 = detect_objects(model2, image.copy(), target_classes=[2, 5], min_confidence=0.4)

    # Объединяем найденные объекты
    all_detections = detections1 + detections2

    print(f"Найдено объектов: {len(all_detections)}")

    # Рисуем прямоугольники
    result_image = draw_detections(image.copy(), all_detections)

    # Сохраняем результат
    output_file = "result.jpg"
    cv2.imwrite(output_file, result_image)

    print(f"Результат сохранён в файл: {output_file}")

    # Показываем изображение
    cv2.imshow("Detected Patterns", result_image)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

