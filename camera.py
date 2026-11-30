import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import os
import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

FACE_MODEL_PATH = os.path.join(BASE_DIR, "blaze_face_short_range.tflite")
HAND_MODEL_PATH = os.path.join(BASE_DIR, "hand_landmarker.task")
EYE_MODEL_PATH = os.path.join(BASE_DIR, 'face_landmarker.task')
MEMES_DIR = os.path.join(BASE_DIR, "meme_photos")

meme_paths = {
    "default": os.path.join(MEMES_DIR, "igor_sinyak.jpg"),
    "call": os.path.join(MEMES_DIR, "pon.jpg"),
    "middle": os.path.join(MEMES_DIR, "gorilla_fck.jpg"),
    "shock": os.path.join(MEMES_DIR, "pepper.jpg"),
    "uff": os.path.join(MEMES_DIR, 'homelander.jpg'),
    "tijutsa": os.path.join(MEMES_DIR, 'green_guy.jpg'),
    "messi": os.path.join(MEMES_DIR, 'messi.jpg')
}

memes = {}
for key, path in meme_paths.items():
    img = cv2.imread(path)
    if img is not None:
        memes[key] = img
    else:
        print(f"Не загрузился мем '{key}' по пути: {path}")

eye_base_options = python.BaseOptions(model_asset_path = 'face_landmarker.task')
eye_options = vision.FaceLandmarkerOptions(
    base_options = eye_base_options,
    running_mode = vision.RunningMode.VIDEO,
)

face_base_options = python.BaseOptions(model_asset_path="blaze_face_short_range.tflite")
face_options = vision.FaceDetectorOptions(
    base_options=face_base_options,
    running_mode=vision.RunningMode.VIDEO,
)

base_options = python.BaseOptions(model_asset_path="hand_landmarker.task")
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.VIDEO,
    num_hands=2,
)

fingers_tips_pips = [(8, 6), (12, 10), (16, 14), (20, 18)]
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),       # большой палец
    (0, 5), (5, 6), (6, 7), (7, 8),       # указательный
    (0, 9), (9, 10), (10, 11), (11, 12),  # средний
    (0, 13), (13, 14), (14, 15), (15, 16),# безымянный
    (0, 17), (17, 18), (18, 19), (19, 20),# мизинец
    (5, 9), (9, 13), (13, 17)             # дуга ладони
]

#-----------------------------MONKEY PON, MESSI--------------------

def detect_gesture(hand, big_is, total_fingers):
    index_up = hand[8].y < hand[6].y
    middle_up = hand[12].y < hand[10].y
    ring_up = hand[16].y < hand[14].y
    pinky_up = hand[20].y < hand[18].y

    # Средний палец вытянут, остальные 3 пальца опущены
    if middle_up and not index_up and not ring_up and not pinky_up:
        return "middle"

    # Жест «звонок»: большой палец и мизинец подняты, остальные 3 опущены
    if big_is and pinky_up and not index_up and not middle_up and not ring_up:
        return "call"
    
    if total_fingers == 5:
        return 'messi'
    return None
#------------------------------------------------------------------

cap = cv2.VideoCapture(0)
frame_idx = 0

with vision.HandLandmarker.create_from_options(options) as landmarker, vision.FaceDetector.create_from_options(face_options) as face_detector, vision.FaceLandmarker.create_from_options(eye_options) as eye_detector:
    while True:
        active_gesture = None
        ok, frame = cap.read()
        eye_ratio = 0.0
        if not ok:
            break

        frame = cv2.flip(frame, 1)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

        frame_idx += 1
        result = landmarker.detect_for_video(mp_image, frame_idx)
        face_result = face_detector.detect_for_video(mp_image, frame_idx)
        eye_result = eye_detector.detect_for_video(mp_image, frame_idx)
        
        
        if eye_result.face_landmarks:
            h, w, c = frame.shape
            eye_points = []
            lm = eye_result.face_landmarks[0]

            # Левый глаз: верх (159), низ (145), уголки (33, 133)
            h_left = abs(lm[159].y - lm[145].y)
            w_left = abs(lm[133].x - lm[33].x)
            left_ratio = h_left / w_left if w_left > 0 else 0.0

            # Правый глаз: верх (386), низ (374), уголки (362, 263)
            h_right = abs(lm[386].y - lm[374].y)
            w_right = abs(lm[263].x - lm[362].x)
            right_ratio = h_right / w_right if w_right > 0 else 0.0

            eye_ratio = (left_ratio + right_ratio) / 2
            cv2.putText(frame, f"Eye: {eye_ratio:.2f}", (20, 40), cv2.FONT_HERSHEY_COMPLEX, 0.8, (0, 255, 0), 2)
            
            #Lips
            lips_points = [61, 291, 13, 14]
            if eye_result.face_landmarks:
                h, w, c = frame.shape
                lip = eye_result.face_landmarks[0]
                
                lip_h = abs(lip[14].y - lip[13].y)
                lip_w = abs(lip[291].x - lip[61].x)
                lip_ratio = lip_h / lip_w if lip_w > 0 else 0.0
                
                cv2.putText(frame, f'Mouth: {lip_ratio:.2f}', (20, 90), cv2.FONT_HERSHEY_COMPLEX, 0.8, (0, 0, 255), 2)

#-----------------------------HOMELANDER--------------------------
            if active_gesture is None and lip_ratio >= 0.25:
                active_gesture = "uff"  # или "tijutsa"
#-----------------------------------------------------------------                

            for lpx in lips_points:
                lx = int(lip[lpx].x * w)
                ly = int(lip[lpx].y * h)
                cv2.circle(frame, (lx, ly), 2, (255, 255, 0), 1)
                            
            
        
        # debug_ids = [66, 105, 70, 296, 334, 300, 61, 291, 13, 14]
        # for idx in debug_ids:
        #     px = int(lm[idx].x * w)
        #     py = int(lm[idx].y * h)
        #     cv2.circle(frame, (px, py), 3, (255, 255, 0), -1)
            
            
        if face_result.detections:
            h, w, c = frame.shape
            face_points = [] 
            face_cnt = 0
            face_cnt = len(face_result.detections) 
            for face in face_result.detections:
                face_box = face.bounding_box
                left_high_point = (face_box.origin_x, face_box.origin_y)
                right_low_point = (face_box.origin_x + face_box.width, face_box.origin_y + face_box.height) 
                cv2.rectangle(frame, left_high_point, right_low_point, (0, 255, 0), 3)
            cv2.putText(frame, f'Faces: {face_cnt}', (20, 455), cv2.FONT_HERSHEY_COMPLEX, 1, (0, 255, 0), 2)
        
#--------------------------PEPPER--------------------------------      
        if active_gesture is None and eye_ratio >=0.42:
            active_gesture = 'shock'
#-----------------------------------------------------------------                

                
        if result.hand_landmarks:
            h, w, _ = frame.shape
            hands_pts = []
            for hand, handedness in zip(result.hand_landmarks, result.handedness):
                    pts = [(int(lm.x * w), int(lm.y * h)) for lm in hand]
                    hands_pts.append(pts)
                    open_four_fingers = 0
                    fingertips = {4, 8, 12, 16, 20}
                    for a, b in HAND_CONNECTIONS:
                        # if pts[a] and pts[b] in fingertips:
                            cv2.line(frame, pts[a], pts[b], (0, 255, 0), 2)
                    
                    for idx, pt in enumerate(pts):
                        if idx in fingertips:
                            cv2.circle(frame, pt, 7, (200, 55, 0), -1)
                            
                        else:
                            cv2.circle(frame, pt, 5, (0, 55, 255), -1)
                            
                    
                    # Рисуем все 21 точку кисти
                    for tips, pips in fingers_tips_pips:
                        if hand[tips].y < hand[pips].y:
                            open_four_fingers += 1
                        
                    big_is = False
                    dx = abs(hand[4].x - hand[2].x)
                    big_is = dx > 0.038
                            
                    total_fingers = open_four_fingers + (1 if big_is else 0)
                    label = handedness[0].category_name
                    label = "Right" if label == "Left" else "Left"
                    
                    if label == "Left":
                        cv2.putText(frame, f"Left: {total_fingers}", (w - 180, h - 55), cv2.FONT_HERSHEY_COMPLEX, 0.9, (0, 255, 0), 2)
                    elif label == "Right":
                        cv2.putText(frame, f"Right: {total_fingers}", (w - 180, h - 25), cv2.FONT_HERSHEY_COMPLEX, 0.9, (0, 255, 0), 2)
                            
                    gesture = detect_gesture(hand, big_is, total_fingers)
                    if gesture is not None:
                        active_gesture = gesture
                        
                        
                    # if total_fingers:
                    #     cv2.putText(frame, "All fingers up", (20, 50), cv2.FONT_HERSHEY_COMPLEX, 1, (0,255,0), 2)
                    # # elif open_four_fingers == 4 and not big_is:
                    # #     cv2.putText(frame, 'Four fingers up', (20, 50), cv2.FONT_HERSHEY_COMPLEX, 1, (0,255,0), 2)
                    # elif total_fingers == 4:
                    #     cv2.putText(frame, "Four fingers up", (20, 50), cv2.FONT_HERSHEY_COMPLEX, 1, (0,255,0), 2)
                    # elif total_fingers == 3:
                    #     cv2.putText(frame, "Three fingers up", (20, 50), cv2.FONT_HERSHEY_COMPLEX, 1, (0,255,0), 2)
                    # elif total_fingers == 2:
                    #     cv2.putText(frame, "Two fingers up", (20, 50), cv2.FONT_HERSHEY_COMPLEX, 1, (0,255,0), 2)
                    # elif total_fingers == 1:
                    #     cv2.putText(frame, "One finger up", (20, 50), cv2.FONT_HERSHEY_COMPLEX, 1, (0,255,0), 2)
                    # elif total_fingers == 0:
                    #     cv2.putText(frame, "Fist", (20, 50), cv2.FONT_HERSHEY_COMPLEX, 1, (0,255,0), 2)     
                
        h, w, _ = frame.shape
        meme_w = 360
        
        
#-------------------------------------------IGOR SINYAK--------------------------------------------
        chosen_key = active_gesture if active_gesture in memes else "default"
        if chosen_key in memes:
            meme_resized = cv2.resize(memes[chosen_key], (meme_w, h))
        else:
            meme_resized = np.zeros((h, meme_w, 3), dtype=np.uint8)

        combined = np.hstack([meme_resized,frame])
        cv2.imshow("Meme Reactor", combined)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

cap.release()
cv2.destroyAllWindows()