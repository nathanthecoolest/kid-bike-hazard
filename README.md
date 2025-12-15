# kid-bike-hazard
Demo implementation of computer vision hazard classifier (high, medium, low) for a children's bike including fine tuning and ONNX conversion for implementation on RPi Zero 2 W with camera image capture and LED lighting according to hazard level.

* Base model is Yolo

* Fine-tuning Training Data:
    * 100 images from BDD100K with manual annotation (see *BDD100K: A Diverse Driving Dataset for Heterogeneous Multitask Learning*)
    * Images with manual annotation (not included in this repo)
        * the model provided in this repo used ~230 photos captured using phones and RPi

* Inference

## Repo Contents

1. directory `preprocessing`: build training data

    a. notebook `"download photos.ipynb"`: download some training images from the BDD100K street image data set

    b. py script `"pi_capture.py"`: script to have RPi capture and save images at regular intervals; constructed so that the script can be run headless (no attached monitor/screen)

    c. notebook `"convert_res.ipynb"`: convert all images in a folder to 320 $\times$ 240

    d. notebook `"annotate files.ipynb"`: provides a simple structure to annotate image classification as 0, 1, 2 (low, medium, high) and save sets of images and classes as numpy arrays. Note that the classifier crops the left and right sides off the image to focus on direction of travel, this notebook automatically crops for annotation display and saved array.

    e. notebook `"augment images.ipynb"`: augment np array image sets by adding variation in perspective (linear distortion), blur, brightness, contrast

2. directory `training`: loading model, training, converting

    a. notebook `"load pretrained model and post train.ipynb"`: build data into Yolo compatible dataset, load Yolo model, post train, save as ONNX (fp32, fp16, and uint8 versions)

    b. onnx models `"hazard_classifier_fp32.onnx", "hazard_classifier_fp16.onnx", "hazard_classifier_unit8.onnx"`: ONNX models built using the notebook, based on YOLOv8n-cls with additional training

    c. directories `"run0", "run1"`: folders containing some informational graphics about the two successive training runs

3. directory `inference`: RPi inference

    a. notebook `"inference testing.ipynb"`: test saved ONNX models with saved images to confirm inference (only) works properly

    b. py script `"test_inference.py"`: similar test to notebook (inference on an image file), but in a script to be tested directly on Pi Zero 2 W

    c. py script `"capture_and_inference.py`": final script that captures images via camera attached to RPi, processes image for network input, runs inference, and turns on LEDs according to inferred hazard level
