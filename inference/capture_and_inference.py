import time
import numpy as np
import onnxruntime as ort
from picamera2 import Picamera2
from PIL import Image  # for crop + resize
from gpiozero import LED

MODEL_PATH = "/home/nathan/Project/hazard_classifier_fp32.onnx"  

IMG_SIZE = 256

CAM_WIDTH = 320
CAM_HEIGHT = 240


def setup_camera():
    picam2 = Picamera2()
    config = picam2.create_still_configuration(
        main={"size": (CAM_WIDTH, CAM_HEIGHT), "format": "RGB888"}
    )
    picam2.configure(config)
    picam2.start()
    time.sleep(0.5)  # small warm-up
    return picam2


def setup_model():
    session_options = ort.SessionOptions()
    session = ort.InferenceSession(
        MODEL_PATH,
        sess_options=session_options,
        providers=["CPUExecutionProvider"],
    )
    input_name = session.get_inputs()[0].name
    return session, input_name


def preprocess_frame(frame, img_size=IMG_SIZE):

    img = Image.fromarray(frame).convert("RGB")

    img = img.crop((80, 0, 240, 240))

    
    img = img.resize((img_size, img_size))

    
    arr = np.array(img).astype(np.float32) / 255.0
    arr = np.transpose(arr, (2, 0, 1))   
    arr = np.expand_dims(arr, axis=0)    

    return arr


def main():
    led_Y = LED(17)
    led_R = LED(27)
    led_R.blink(0.4,0.2)
    led_Y.blink(0.4,0.2)
    print("Initializing camera and model...")
    picam2 = setup_camera()
    session, input_name = setup_model()
    
    saved_times = []
    led_R.off()
    led_Y.off()
    try:
        while True:
            t = time.time()
            frame = picam2.capture_array("main") 

            input_tensor = preprocess_frame(frame)

            
            outputs = session.run(None, {input_name: input_tensor})
            logits = outputs[0]  

            hazard_level = int(np.argmax(logits, axis=1)[0])
            if hazard_level == 0:
                led_R.off()
                led_Y.off()
            elif hazard_level == 1:
                led_Y.on()
                led_R.off()
            elif hazard_level == 2:
                led_R.on()
                led_Y.off()
                
            timestamp = time.strftime("%H:%M:%S")
            print(f"[{timestamp}] hazard_level = {hazard_level}", flush=True)
            saved_times.append(time.time() - t)
            print(f'average time: {np.round(np.mean(saved_times)*1000)} ms')

            time.sleep(0.3)

    except KeyboardInterrupt:
        print("\nStopping inference loop.")
        led_R.off()
        led_Y.off()
    finally:
        picam2.stop()


if __name__ == "__main__":
    main()
