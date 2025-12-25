import cv2
import numpy as np
from multiprocessing import shared_memory
from pycoral.adapters.common import input_size
from pycoral.adapters.detect import get_objects
from pycoral.utils.dataset import read_label_file
from pycoral.utils.edgetpu import make_interpreter, run_inference

# Configuration
MODEL_PATH = 'mobilenet_ssd_v2_coco_quant_postprocess_edgetpu.tflite'
LABEL_PATH = 'coco_labels.txt'
SHM_NAME = 'video_frame'
SHM_FRAME_SHAPE = (300, 300, 3)  # Match this in your writer script
TOP_K = 10
THRESHOLD = 0.1
TARGET_OBJECT = "chair"  # <-- Change this to desired object name (e.g. "dog", "car")

def append_objs_to_img(cv2_im, inference_size, objs, labels, target_label):
    height, width, _ = cv2_im.shape
    scale_x, scale_y = width / inference_size[0], height / inference_size[1]
    for obj in objs:
        label_name = labels.get(obj.id, str(obj.id))
        if label_name != target_label:
            continue  # Skip objects that don't match target

        bbox = obj.bbox.scale(scale_x, scale_y)
        x0, y0 = int(bbox.xmin), int(bbox.ymin)
        x1, y1 = int(bbox.xmax), int(bbox.ymax)

        percent = int(100 * obj.score)
        label = '{}% {}'.format(percent, label_name)

        cv2.rectangle(cv2_im, (x0, y0), (x1, y1), (0, 255, 0), 2)
        cv2.putText(cv2_im, label, (x0, y0 + 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 0, 0), 2)
    return cv2_im

def main():
    print(f'Loading model: {MODEL_PATH}')
    interpreter = make_interpreter(MODEL_PATH)
    interpreter.allocate_tensors()

    labels = read_label_file(LABEL_PATH)
    inference_size = input_size(interpreter)

    # Connect to shared memory
    shm = shared_memory.SharedMemory(name=SHM_NAME)
    frame_np = np.ndarray(SHM_FRAME_SHAPE, dtype=np.uint8, buffer=shm.buf)

    try:
        while True:
            frame = frame_np.copy()
            rgb_resized = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            run_inference(interpreter, rgb_resized.tobytes())

            objs = get_objects(interpreter, THRESHOLD)[:TOP_K]
            display_frame = append_objs_to_img(frame.copy(), inference_size, objs, labels, TARGET_OBJECT)

            cv2.imshow('Filtered Detection', display_frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    except KeyboardInterrupt:
        pass
    finally:
        cv2.destroyAllWindows()
        shm.close()

if __name__ == '__main__':
    main()
