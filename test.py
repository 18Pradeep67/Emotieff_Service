# File: test_mediapipe.py
# Purpose: Standalone script to test MediaPipe FaceMesh on a video.
# This script processes frame-by-frame to conserve memory.

import mediapipe as mp
import cv2
import numpy as np
import math
import os
import json
from pathlib import Path

# --- ⭐️ 1. CONFIGURE YOUR VIDEO FILE HERE ⭐️ ---
VIDEO_FILE_PATH = "sample.mp4"
# -----------------------------------------------

# --- Configuration ---
MODEL_FILE = "face_landmarker.task"

# MediaPipe setup
BaseOptions = mp.tasks.BaseOptions
FaceLandmarker = mp.tasks.vision.FaceLandmarker
FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
FaceLandmarkerResult = mp.tasks.vision.FaceLandmarkerResult
VisionRunningMode = mp.tasks.vision.RunningMode

def euler_from_matrix(matrix) -> (float, float, float):
    """
S
    Extracts Pitch, Yaw, and Roll from a 4x4 transformation matrix.
    Returns angles in degrees.
    """
    # Z-Y-X rotation convention
    # sy = sqrt(R00^2 + R10^2)
    sy = math.sqrt(matrix[0,0] * matrix[0,0] + matrix[1,0] * matrix[1,0])
    
    singular = sy < 1e-6 # Check for singularity
    
    if not singular:
        pitch = math.atan2(-matrix[2,0], sy)
        yaw = math.atan2(matrix[1,0], matrix[0,0])
        roll = math.atan2(matrix[2,1], matrix[2,2])
    else:
        # Gimbal lock case
        pitch = math.atan2(-matrix[2,0], sy)
        yaw = 0
        roll = math.atan2(-matrix[1,2], matrix[1,1])
        
    # Convert from radians to degrees
    return pitch * 180 / math.pi, yaw * 180 / math.pi, roll * 180 / math.pi

def run_analysis():
    """
    Analyzes the video file frame-by-frame for head pose and blendshapes.
    """
    if not Path(MODEL_FILE).exists():
        print(f"❌ Error: Model file not found at {MODEL_FILE}")
        print("   Download it from: https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task")
        return

    if not Path(VIDEO_FILE_PATH).exists():
        print(f"❌ Error: Video file not found at {VIDEO_FILE_PATH}")
        print("   Please check the 'VIDEO_FILE_PATH' variable.")
        return

    # --- 1. Initialize the FaceLandmarker ---
    print(f"⏳ Loading MediaPipe FaceLandmarker model...")
    options = FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=MODEL_FILE),
        running_mode=VisionRunningMode.VIDEO,
        output_face_blendshapes=True,                # Ask for blendshapes (AUs)
        output_facial_transformation_matrixes=True,  # Ask for head pose matrix
    )
    
    with FaceLandmarker.create_from_options(options) as landmarker:
        print("✅ Model loaded. Starting video processing...")
        
        cap = cv2.VideoCapture(VIDEO_FILE_PATH)
        if not cap.isOpened():
            print(f"❌ Error opening video file: {VIDEO_FILE_PATH}")
            return

        # --- 2. Data Accumulators ---
        analyzed_frames = 0
        total_pitch, total_yaw, total_roll = 0.0, 0.0, 0.0
        # This dict will store the sum of all blendshape scores
        total_blendshapes = {}

        while True:
            ret, frame = cap.read()
            if not ret:
                break # Video is over

            # Get the frame timestamp (required by video mode)
            timestamp_ms = int(cap.get(cv2.CAP_PROP_POS_MSEC))
            
            # Convert BGR (OpenCV) frame to RGB (MediaPipe)
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

            # --- 3. Run Analysis (Frame by Frame) ---
            result = landmarker.detect_for_video(mp_image, timestamp_ms)

            # Check if a face was detected
            if result and result.face_blendshapes:
                analyzed_frames += 1
                
                # --- 4. Extract & Accumulate Head Pose ---
                matrix = np.array(result.facial_transformation_matrixes[0])
                pitch, yaw, roll = euler_from_matrix(matrix)
                total_pitch += pitch
                total_yaw += yaw
                total_roll += roll

                # --- 5. Extract & Accumulate Blendshapes ---
                blendshapes = result.face_blendshapes[0]
                for b in blendshapes:
                    name = b.category_name
                    score = b.score
                    # Add to the dictionary, initializing if it's the first time
                    total_blendshapes[name] = total_blendshapes.get(name, 0.0) + score
        
        cap.release()
        print(f"✅ Analysis complete. Processed {analyzed_frames} frames.")

        # --- 6. Calculate Averages ---
        if analyzed_frames > 0:
            avg_metrics = {
                "status": "success",
                "avg_head_pitch": total_pitch / analyzed_frames,
                "avg_head_yaw": total_yaw / analyzed_frames,
                "avg_head_roll": total_roll / analyzed_frames,
                "avg_blendshapes": {
                    # Calculate average for each blendshape
                    name: total_score / analyzed_frames 
                    for name, total_score in total_blendshapes.items()
                },
                "analyzed_frames": analyzed_frames
            }
            
            print("\n--- 📊 Final Result (JSON) ---")
            # Use json.dumps for pretty printing
            print(json.dumps(avg_metrics, indent=2))
            
            print("\n--- 💡 Key Blendshape Averages (for RASA prompt) ---")
            print(f"   - browDown (Focus/Confusion): {avg_metrics['avg_blendshapes'].get('browDownLeft', 0.0):.4f}")
            print(f"   - eyeBlink (Nervousness):    {avg_metrics['avg_blendshapes'].get('eyeBlinkLeft', 0.0):.4f}")
            print(f"   - mouthSmile (Confidence):   {avg_metrics['avg_blendshapes'].get('mouthSmileLeft', 0.0):.4f}")
            
        else:
            print("⚠️ No faces were detected in the video.")

# --- 4. Main execution block ---
if __name__ == "__main__":
    run_analysis()