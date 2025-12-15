import onnxruntime as ort
import numpy as np
from PIL import Image
from time import time

def preprocess_image(path, img_size=256, show = False):
    img = Image.open(path).convert("RGB")
    img = img.crop((80,0,240,240))
    img = img.resize((img_size, img_size))
    arr = np.array(img).astype(np.float16) / 255.0
    arr = np.transpose(arr, (2, 0, 1)) 
    arr = np.expand_dims(arr, axis=0)  
    return arr

HAZARD_NAMES = {0: "low", 1: "medium", 2: "high"}
sess = ort.InferenceSession("hazard_classifier_fp16.onnx", providers=["CPUExecutionProvider"])

input_name = sess.get_inputs()[0].name
output_name = sess.get_outputs()[0].name
print("Input:", input_name, sess.get_inputs()[0].shape)
print("Output:", output_name, sess.get_outputs()[0].shape)

t = time()

img_path = 'test_img.jpg'
inp = preprocess_image(img_path, img_size=256, show=True)

outputs = sess.run([output_name], {input_name: inp})[0]  # shape (1,3) for 3 classes
probs = outputs[0]
pred_class = int(np.argmax(probs))

print(f'{time()-t} seconds')

print("Predicted class:", pred_class, HAZARD_NAMES[pred_class])
print("Raw logits/probs:", probs)
