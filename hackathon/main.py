import cv2
import numpy as np
import speech_recognition as sr
import threading
import queue
import time
import requests
import json
import pygame
import os
import asyncio
##from gpiozero import Servo, Button
from time import sleep
from multiprocessing import shared_memory
from pycoral.adapters.common import input_size
from pycoral.adapters.detect import get_objects
from pycoral.utils.edgetpu import make_interpreter, run_inference
from io import BytesIO
from PIL import Image
from lmnt.api import Speech
import dotenv

# Load environment variables for LMNT API
dotenv.load_dotenv()

# ===== GPIO Configuration =====
GPIO_PIN = 14  # Servo pin
MIN_PW = 0.0005
MAX_PW = 0.0024

### Tactile switch pins - Three switches
##TRACKING_PIN = 17      # Start microphone and tracking
##RESET_PIN = 27         # Reset system
##GEMINI_PIN = 22        # Capture image and call Gemini API

# Create servo and button instances
##servo = Servo(GPIO_PIN, min_pulse_width=MIN_PW, max_pulse_width=MAX_PW)
##btn_tracking = Button(TRACKING_PIN, pull_up=True)
##btn_reset = Button(RESET_PIN, pull_up=True)
##btn_gemini = Button(GEMINI_PIN, pull_up=True)

# ===== Global Control Variables =====
system_state = "WAITING"  # WAITING, TRACKING, GEMINI_PROCESSING
global_reset_flag = False
gemini_request_flag = False

# ===== Servo Configuration =====
##MIN_ANGLE = 0
##MAX_ANGLE = 180
##current_angle = 90
##target_angle = 90

##SERVO_LEFT = 0      
##SERVO_CENTER = 90   
##SERVO_RIGHT = 180   
##SERVO_RESPONSE_ZONE = 50

# Parallel servo movement system
SERVO_INCREMENTS = 20
movement_active = False
movement_lock = threading.Lock()
servo_queue = queue.Queue()
servo_thread = None

# ===== Vision Configuration =====
MODEL_PATH = 'mobilenet_ssd_v2_coco_quant_postprocess_edgetpu.tflite'
SHM_NAME = 'video_frame'
SHM_FRAME_SHAPE = (300, 300, 3)
TOP_K = 10
THRESHOLD = 0.3
MIN_MATCH_THRESHOLD = 25
EXPAND_PIXELS = 40

# COCO labels
coco_labels = {
    0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 4: "airplane", 5: "bus", 6: "train", 7: "truck", 8: "boat",
    9: "traffic light", 10: "fire hydrant", 12: "stop sign", 13: "parking meter", 14: "bench", 15: "bird", 16: "cat",
    17: "dog", 18: "horse", 19: "sheep", 20: "cow", 21: "elephant", 22: "bear", 23: "zebra", 24: "giraffe",
    26: "backpack", 27: "umbrella", 30: "handbag", 31: "tie", 32: "suitcase", 33: "frisbee", 34: "skis",
    35: "snowboard", 36: "sports ball", 37: "kite", 38: "baseball bat", 39: "baseball glove", 40: "skateboard",
    41: "surfboard", 42: "tennis racket", 43: "bottle", 45: "wine glass", 46: "cup", 47: "fork", 48: "knife",
    49: "spoon", 50: "bowl", 51: "banana", 52: "apple", 53: "sandwich", 54: "orange", 55: "broccoli", 56: "carrot",
    57: "hot dog", 58: "pizza", 59: "donut", 60: "cake", 61: "chair", 62: "couch", 63: "potted plant", 64: "bed",
    66: "dining table", 69: "toilet", 71: "tv", 72: "laptop", 73: "mouse", 74: "remote", 75: "keyboard",
    76: "cell phone", 77: "microwave", 78: "oven", 79: "toaster", 80: "sink", 81: "refrigerator", 83: "book",
    84: "clock", 85: "vase", 86: "scissors", 87: "teddy bear", 88: "hair drier", 89: "toothbrush"
}

label_to_id = {v.lower(): k for k, v in coco_labels.items()}
##print(label_to_id)

def wait_for_button_press():
    """Wait for initial button press and return the selected mode"""
    print("\n" + "="*60)
    print("THREE-SWITCH CONTROL SYSTEM READY")
    print("="*60)
    print("Press a tactile switch to choose mode:")
    print("GPIO 17 (TRACKING) - Start object tracking with voice")
    print("GPIO 22 (GEMINI) - Capture image and analyze with AI")
    print("GPIO 27 (RESET) - Available during tracking")
    print("="*60)

wait_for_button_press()
