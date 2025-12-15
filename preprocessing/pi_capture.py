import time
import os
from datetime import datetime
from picamera2 import Picamera2

width = 320
height = 240
interval = 5              
duration = 120 #15 * 60      


# save folder
folder = "dataset_" + datetime.now().strftime("%Y%m%d_%H%M%S")
os.makedirs(folder, exist_ok=True)

picam2 = Picamera2()
config = picam2.create_still_configuration(
    main={"size": (width, height), "format": "RGB888"},
    buffer_count=2
)
picam2.configure(config)
picam2.start()
time.sleep(1) # warm up

take_photos = True
start_time = time.time()
while take_photos:
    
    filename = os.path.join(folder, f"{i}.jpg")
    picam2.capture_file(filename)

    elapsed = time.time() - start_time
    if elapsed > duration:
        break

    time.sleep(interval)

picam2.stop()