import cv2
import mediapipe as mp
import time
from exercises.biceps_curl import BicepsCurlPreprocessor
from exercises.lateral_raise import LateralRaisePreprocessor

# ==========================================
# 1. AYARLAR
# ==========================================
SECILI_HAREKET = "BICEPS_CURL"  # "BICEPS_CURL" veya "LATERAL_RAISE"
MODEL_COMPLEXITY = 1            # Canlı testte 1 (hızlı), offline video/CSV çıkarmada 2 (ağır/hassas)

if SECILI_HAREKET == "BICEPS_CURL":
    preprocessor = BicepsCurlPreprocessor()
elif SECILI_HAREKET == "LATERAL_RAISE":
    preprocessor = LateralRaisePreprocessor()

# ==========================================
# 2. KAMERA VE MEDIAPIPE BAŞLATMA
# ==========================================
url = "https://192.168.137.213:8080/video"
cap = cv2.VideoCapture(0)
# Kameradan gereksiz 1080p/4K çekip CPU'yu yormamak için çözünürlüğü 720p'ye sabitle
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

mp_pose = mp.solutions.pose
pencere_adi = f'Yapay Zeka Koc - OOP Mimari - {SECILI_HAREKET}'
cv2.namedWindow(pencere_adi, cv2.WINDOW_NORMAL)
cv2.resizeWindow(pencere_adi, 1280, 720)

def fmt_deg(val):
    return f"{int(val)}" if val is not None else "-"

def fmt_f(val):
    return f"{val:+.2f}" if val is not None else "-"

prev_time = time.time()

with mp_pose.Pose(
    model_complexity=MODEL_COMPLEXITY,
    min_detection_confidence=0.6,
    min_tracking_confidence=0.6
) as pose:
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            print("Görüntü akışı kesildi.")
            break

        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape

        # --- FPS OPTİMİZASYONU: MediaPipe'a küçük kare ver, büyük kareye çiz ---
        # En-boy oranı korunduğu için normalize (0-1) koordinatlar büyük ekrana birebir oturur
        mp_h = 360
        mp_w = int(w * (mp_h / h))
        small_frame = cv2.resize(frame, (mp_w, mp_h))

        image_rgb = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)
        image_rgb.flags.writeable = False  # RAM kopyalamasını engeller
        results = pose.process(image_rgb)

        if results.pose_landmarks:
            # --- HAREKET: BICEPS CURL ---
            if SECILI_HAREKET == "BICEPS_CURL":
                features, noktalar, vis = preprocessor.process_frame(
                    results.pose_landmarks.landmark, w, h)

                if vis["omuz"] and vis["dirsek"]:
                    cv2.line(frame, noktalar["omuz"], noktalar["dirsek"], (0, 255, 0), 5)
                if vis["dirsek"] and vis["bilek"]:
                    cv2.line(frame, noktalar["dirsek"], noktalar["bilek"], (0, 255, 0), 5)
                if vis["bilek"] and vis["parmak"]:
                    cv2.line(frame, noktalar["bilek"], noktalar["parmak"], (0, 255, 0), 5)

                if vis["omuz"] and vis["kalca"]:
                    cv2.line(frame, noktalar["omuz"], noktalar["kalca"], (255, 140, 0), 5)
                if vis["kalca"] and vis["diz"]:
                    cv2.line(frame, noktalar["kalca"], noktalar["diz"], (255, 140, 0), 5)

                for key, pt in noktalar.items():
                    if vis[key]:
                        cv2.circle(frame, pt, 6, (0, 0, 255), -1)

                cv2.putText(frame, f"1. Bilek Acisi: {fmt_deg(features['bilek_acisi'])}", (20, 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)
                cv2.putText(frame, f"2. Biceps Acisi: {fmt_deg(features['biceps_acisi'])}", (20, 75),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 0), 2)
                cv2.putText(frame, f"3. Kol Y Dikligi: {fmt_deg(features['yercekimi_acisi'])}", (20, 110),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)
                cv2.putText(frame, f"4. Govde Egim (Lean): {fmt_deg(features['govde_egim_acisi'])}", (20, 145),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 165, 255), 2)
                cv2.putText(frame, f"5. Kalca-Diz Acisi: {fmt_deg(features['kalca_diz_acisi'])}", (20, 180),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 165, 255), 2)

                cv2.putText(frame, f"Norm Dirsek: ({fmt_f(features['dirsek_x'])}, {fmt_f(features['dirsek_y'])})",
                            (20, 225), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 100, 255), 2)
                cv2.putText(frame, f"Norm Bilek : ({fmt_f(features['bilek_x'])}, {fmt_f(features['bilek_y'])})",
                            (20, 255), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 100, 255), 2)
                cv2.putText(frame, f"Norm Parmak: ({fmt_f(features['parmak_x'])}, {fmt_f(features['parmak_y'])})",
                            (20, 285), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 100, 255), 2)
                cv2.putText(frame, f"Govde Birim (Kalca): ({fmt_f(features['kalca_x'])}, {fmt_f(features['kalca_y'])})",
                            (20, 315), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (100, 255, 100), 2)
                cv2.putText(frame, f"Norm Diz   : ({fmt_f(features['diz_x'])}, {fmt_f(features['diz_y'])})",
                            (20, 345), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (100, 255, 100), 2)

            # --- HAREKET: LATERAL RAISE ---
            elif SECILI_HAREKET == "LATERAL_RAISE":
                metrics_r, metrics_l, egilme_orani, noktalar, vis = preprocessor.process_frame(
                    results.pose_landmarks.landmark, w, h)

                if vis["r_omuz"] and vis["r_dirsek"]:
                    cv2.line(frame, noktalar["r_omuz"], noktalar["r_dirsek"], (0, 255, 0), 5)
                if vis["r_dirsek"] and vis["r_bilek"]:
                    cv2.line(frame, noktalar["r_dirsek"], noktalar["r_bilek"], (0, 255, 0), 5)
                if vis["r_omuz"] and vis["r_kalca"]:
                    cv2.line(frame, noktalar["r_omuz"], noktalar["r_kalca"], (255, 100, 0), 4)

                if vis["l_omuz"] and vis["l_dirsek"]:
                    cv2.line(frame, noktalar["l_omuz"], noktalar["l_dirsek"], (0, 255, 0), 5)
                if vis["l_dirsek"] and vis["l_bilek"]:
                    cv2.line(frame, noktalar["l_dirsek"], noktalar["l_bilek"], (0, 255, 0), 5)
                if vis["l_omuz"] and vis["l_kalca"]:
                    cv2.line(frame, noktalar["l_omuz"], noktalar["l_kalca"], (255, 100, 0), 4)

                if vis["r_omuz"] and vis["l_omuz"]:
                    cv2.line(frame, noktalar["r_omuz"], noktalar["l_omuz"], (0, 255, 255), 2)

                for pt_key in noktalar:
                    if vis[pt_key]:
                        cv2.circle(frame, noktalar[pt_key], 6, (0, 0, 255), -1)

                cv2.putText(frame, f"1. Kol Kalkis Acisi (Sag/Sol): {fmt_deg(metrics_r[0])} / {fmt_deg(metrics_l[0])}",
                            (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                cv2.putText(frame, f"2. Dirsek Bukulme (Sag/Sol): {fmt_deg(metrics_r[1])} / {fmt_deg(metrics_l[1])}",
                            (20, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
                cv2.putText(frame, f"3. Govde Salinim (Sag/Sol): {fmt_deg(metrics_r[2])} / {fmt_deg(metrics_l[2])}",
                            (20, 140), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                cv2.putText(frame, f"4. Omuz Silkme (Sag/Sol): {fmt_deg(metrics_r[3])} / {fmt_deg(metrics_l[3])}",
                            (20, 180), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
                cv2.putText(frame,
                            f"5. Sentetik Z-Ekseni: {egilme_orani:.2f}" if egilme_orani is not None else "5. Sentetik Z-Ekseni: -",
                            (20, 220), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 100, 255), 2)

        # --- CANLI FPS SAYACI ---
        curr_time = time.time()
        fps = 1.0 / max(curr_time - prev_time, 1e-6)
        prev_time = curr_time
        cv2.putText(frame, f"FPS: {int(fps)} (M{MODEL_COMPLEXITY})", (w - 190, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

        cv2.imshow(pencere_adi, frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()