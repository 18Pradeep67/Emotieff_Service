# File: emotieff_server.py
# Environment: emotienv
# Purpose: A hybrid microservice for BOTH EmotiEffLib (Emotions)
#          AND MediaPipe (Blendshapes/Pose) analysis.

import uvicorn
import cv2
import numpy as np
import os
import shutil
import uuid
from pathlib import Path
from fastapi import FastAPI, File, UploadFile, HTTPException
from contextlib import asynccontextmanager
import asyncio
import traceback
import sys
import torch
import math

# --- 1. Import MediaPipe ---
import mediapipe as mp
BaseOptions = mp.tasks.BaseOptions
FaceLandmarker = mp.tasks.vision.FaceLandmarker
FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
FaceLandmarkerResult = mp.tasks.vision.FaceLandmarkerResult
VisionRunningMode = mp.tasks.vision.RunningMode

# --- 2. Add the cloned EmotiEffLib repo to the Python Path ---
script_dir = Path(__file__).parent.resolve()
emotiefflib_repo_path = script_dir / "EmotiEffLib"
if not emotiefflib_repo_path.exists():
    print(f"❌ Error: 'EmotiEffLib' repo folder not found at {emotiefflib_repo_path}")
    EMOTIEFFLIB_AVAILABLE = False
else:
    sys.path.append(str(emotiefflib_repo_path))
    try:
        from emotiefflib.facial_analysis import EmotiEffLibRecognizerTorch
        EMOTIEFFLIB_CLASS = EmotiEffLibRecognizerTorch
        EMOTIEFFLIB_AVAILABLE = True
        print("EmotiEffLib components found in cloned repo.")
    except ImportError:
        print("⚠️ 'EmotiEffLibRecognizerTorch' could not be imported.")
        EMOTIEFFLIB_AVAILABLE = False
    except Exception as e:
        print(f"❌ Error importing EmotiEffLib: {e}")
        EMOTIEFFLIB_AVAILABLE = False


# --- Configuration ---
UPLOAD_DIR = Path("temp_uploads_emotieff")
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
MEDIAPIPE_MODEL_FILE = "face_landmarker.task"

# --- Global Model Variables ---
emotieff_model = None
mediapipe_landmarker = None
emotion_labels = [
    'Anger', 'Disgust', 'Fear', 'Happiness', 
    'Neutral', 'Sadness', 'Surprise', 'Contempt'
]

# --- MediaPipe Helper Function ---
def euler_from_matrix(matrix) -> (float, float, float):
    sy = math.sqrt(matrix[0,0] * matrix[0,0] + matrix[1,0] * matrix[1,0])
    singular = sy < 1e-6
    if not singular:
        pitch = math.atan2(-matrix[2,0], sy); yaw = math.atan2(matrix[1,0], matrix[0,0]); roll = math.atan2(matrix[2,1], matrix[2,2])
    else:
        pitch = math.atan2(-matrix[2,0], sy); yaw = 0; roll = math.atan2(-matrix[1,2], matrix[1,1])
    return pitch * 180 / math.pi, yaw * 180 / math.pi, roll * 180 / math.pi

@asynccontextmanager
async def lifespan(app: FastAPI):
    # (This function is unchanged from before)
    global emotieff_model, mediapipe_landmarker, emotion_labels
    
    if EMOTIEFFLIB_AVAILABLE:
        try:
            print(f"⏳ Loading EmotiEffLib model ('enet_b0_8_best_afew')...")
            model_name = 'enet_b0_8_best_afew'
            emotieff_model = EMOTIEFFLIB_CLASS(model_name=model_name)
            emotieff_model.device = "cuda" if torch.cuda.is_available() else "cpu"
            if hasattr(emotieff_model, 'model') and emotieff_model.device == "cuda":
                emotieff_model.model.to(torch.device("cuda"))
            print(f"✅ EmotiEffLib model loaded on {emotieff_model.device}.")
            if hasattr(emotieff_model, 'idx_to_emotion_class'):
                emotion_labels = [l.lower() for l in emotieff_model.idx_to_emotion_class.values()]
            print(f"   EmotiEffLib emotions: {emotion_labels}")
        except Exception as e:
            print(f"❌ Error loading EmotiEffLib model: {e}")
            traceback.print_exc()
    
    if not Path(MEDIAPIPE_MODEL_FILE).exists():
        print(f"❌ Error: MediaPipe model file not found at {MEDIAPIPE_MODEL_FILE}")
    else:
        try:
            print(f"⏳ Loading MediaPipe FaceLandmarker model...")
            options = FaceLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=MEDIAPIPE_MODEL_FILE),
                running_mode=VisionRunningMode.VIDEO,
                output_face_blendshapes=True,
                output_facial_transformation_matrixes=True,
            )
            mediapipe_landmarker = FaceLandmarker.create_from_options(options)
            print("✅ MediaPipe model loaded.")
        except Exception as e:
            print(f"❌ Error loading MediaPipe model: {e}")
            traceback.print_exc()
    
    yield
    
    if mediapipe_landmarker:
        mediapipe_landmarker.close()
    print("Shutting down EmotiEffLib/MediaPipe service...")


app = FastAPI(lifespan=lifespan)

def analyze_video_sync(video_path: Path, file_id: str) -> dict:
    global emotieff_model, mediapipe_landmarker, emotion_labels
    if not emotieff_model or not mediapipe_landmarker:
        return {"status": "error_models_not_fully_loaded"}
    
    try:
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            return {"status": "error_opening_video"}

        # --- Accumulators for BOTH models ---
        mp_analyzed_frames = 0
        total_pitch, total_yaw, total_roll = 0.0, 0.0, 0.0
        total_blendshapes = {}
        
        emo_analyzed_frames = 0
        total_emotion_scores = np.zeros(len(emotion_labels))
        
        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_interval = 1
        if fps and fps > 5:
            frame_interval = int(fps / 5)
        
        # --- ⭐️⭐️ FIX 1: Initialize frame_count ⭐️⭐️ ---
        frame_count = 0 

        print(f"[{file_id}] Analyzing video... (FPS: {fps}, Interval: {frame_interval})")

        while True:
            ret, frame_bgr = cap.read()
            if not ret: break

            if frame_count % frame_interval == 0:
                
                # --- Run EmotiEffLib Analysis ---
                labels, scores_array = emotieff_model.predict_emotions([frame_bgr])
                if scores_array is not None and scores_array.size > 0:
                    total_emotion_scores += scores_array[0]
                    emo_analyzed_frames += 1

                # --- Run MediaPipe Analysis ---
                rgb_frame = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
                
                # --- ⭐️⭐️ FIX 2: Use reliable frame_count as timestamp ⭐️⭐️ ---
                mp_result = mediapipe_landmarker.detect_for_video(mp_image, frame_count) 

                if mp_result and mp_result.face_blendshapes:
                    mp_analyzed_frames += 1
                    
                    matrix = np.array(mp_result.facial_transformation_matrixes[0])
                    pitch, yaw, roll = euler_from_matrix(matrix)
                    total_pitch += pitch; total_yaw += yaw; total_roll += roll

                    for b in mp_result.face_blendshapes[0]:
                        total_blendshapes[b.category_name] = total_blendshapes.get(b.category_name, 0.0) + b.score
            
            frame_count += 1 # Increment the counter

        cap.release()

        # --- Build the Final Combined JSON (Unchanged) ---
        final_result = {}
        if emo_analyzed_frames > 0:
            avg_scores = total_emotion_scores / emo_analyzed_frames
            probabilities = {label: float(score) for label, score in zip(emotion_labels, avg_scores)}
            dominant_emotion = max(probabilities, key=probabilities.get)
            final_result["emotieff_summary"] = {
                "status": "success", "dominant_emotion": dominant_emotion,
                "avg_emotion_scores": probabilities, "analyzed_frames": emo_analyzed_frames
            }
        else:
            final_result["emotieff_summary"] = {"status": "no_faces_detected"}

        if mp_analyzed_frames > 0:
            final_result["mediapipe_summary"] = {
                "status": "success",
                "avg_head_pitch": total_pitch / mp_analyzed_frames,
                "avg_head_yaw": total_yaw / mp_analyzed_frames,
                "avg_head_roll": total_roll / mp_analyzed_frames,
                "avg_blendshapes": {
                    name: total_score / mp_analyzed_frames 
                    for name, total_score in total_blendshapes.items()
                },
                "analyzed_frames": mp_analyzed_frames
            }
        else:
            final_result["mediapipe_summary"] = {"status": "no_faces_detected"}

        print(f"[{file_id}] Analysis complete. EmotiEff: {emo_analyzed_frames} frames, MediaPipe: {mp_analyzed_frames} frames.")
        return final_result

    except Exception as e:
        print(f"❌ Error during video analysis: {e}")
        traceback.print_exc()
        return {"status": "error_analysis_failed", "detail": str(e)}

@app.post("/analyze_video")
async def analyze_video_endpoint(video: UploadFile = File(...)):
    # (This endpoint is unchanged)
    if not emotieff_model or not mediapipe_landmarker:
        raise HTTPException(status_code=503, detail="One or more models are not loaded.")

    file_id = str(uuid.uuid4())
    temp_video_path = UPLOAD_DIR / f"temp_{file_id}{Path(video.filename).suffix}"
    try:
        with temp_video_path.open("wb") as buffer:
            shutil.copyfileobj(video.file, buffer)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Could not save video file: {e}")
    finally:
        await video.close()
    
    loop = asyncio.get_running_loop()
    try:
        analysis_result = await loop.run_in_executor(
            None, analyze_video_sync, temp_video_path, file_id
        )
    except Exception as e:
        print(f"❌ Main analysis task failed: {e}")
        analysis_result = {"status": "error_task_failed", "detail": str(e)}
    finally:
        temp_video_path.unlink(missing_ok=True)

    if "error" in analysis_result.get("status", ""):
        raise HTTPException(status_code=500, detail=analysis_result)

    return analysis_result


if __name__ == "__main__":
    print("🚀 Starting Hybrid EmotiEff/MediaPipe Microservice on http://localhost:8001")
    uvicorn.run("emotieff_server:app", host="localhost", port=8001, reload=True)