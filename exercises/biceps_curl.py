import numpy as np
from core.base_exercise import BaseExercise


class BicepsCurlPreprocessor(BaseExercise):
    def __init__(self):
        super().__init__()

    def process_frame(self, pose_landmarks, w, h):
        # Hangi profil kameraya daha net dönükse (omuz + dirsek + kalça görünürlüğü) o tarafı seç
        vis_right = (pose_landmarks[12].visibility +
                     pose_landmarks[14].visibility +
                     pose_landmarks[24].visibility)
        vis_left = (pose_landmarks[11].visibility +
                    pose_landmarks[13].visibility +
                    pose_landmarks[23].visibility)

        if vis_right > vis_left:
            omuz_idx, dirsek_idx, bilek_idx = 12, 14, 16
            isaret_idx, serce_idx = 20, 18
            kalca_idx, diz_idx = 24, 26
        else:
            omuz_idx, dirsek_idx, bilek_idx = 11, 13, 15
            isaret_idx, serce_idx = 19, 17
            kalca_idx, diz_idx = 23, 25

        vis = {
            "omuz": pose_landmarks[omuz_idx].visibility > self.visibility_threshold,
            "dirsek": pose_landmarks[dirsek_idx].visibility > self.visibility_threshold,
            "bilek": pose_landmarks[bilek_idx].visibility > self.visibility_threshold,
            "parmak": (pose_landmarks[isaret_idx].visibility > self.visibility_threshold and
                       pose_landmarks[serce_idx].visibility > self.visibility_threshold),
            "kalca": pose_landmarks[kalca_idx].visibility > self.visibility_threshold,
            "diz": pose_landmarks[diz_idx].visibility > self.visibility_threshold,
        }

        omuz = np.array([pose_landmarks[omuz_idx].x * w, pose_landmarks[omuz_idx].y * h])
        dirsek = np.array([pose_landmarks[dirsek_idx].x * w, pose_landmarks[dirsek_idx].y * h])
        bilek = np.array([pose_landmarks[bilek_idx].x * w, pose_landmarks[bilek_idx].y * h])

        isaret = np.array([pose_landmarks[isaret_idx].x * w, pose_landmarks[isaret_idx].y * h])
        serce = np.array([pose_landmarks[serce_idx].x * w, pose_landmarks[serce_idx].y * h])
        parmak = (isaret + serce) / 2.0

        kalca = np.array([pose_landmarks[kalca_idx].x * w, pose_landmarks[kalca_idx].y * h])
        diz = np.array([pose_landmarks[diz_idx].x * w, pose_landmarks[diz_idx].y * h])

        # --- 1. AÇI ÖZELLİKLERİ (5 Açı) ---
        bilek_acisi = self.calculate_angle_2d(dirsek, bilek, parmak) if (
            vis["dirsek"] and vis["bilek"] and vis["parmak"]) else None
        biceps_acisi = self.calculate_angle_2d(omuz, dirsek, bilek) if (
            vis["omuz"] and vis["dirsek"] and vis["bilek"]) else None
        yercekimi_acisi = self.calculate_gravity_angle_2d(omuz, dirsek) if (
            vis["omuz"] and vis["dirsek"]) else None

        # YENİ: Gövde eğimi (Lean Back) ve Kalça-Diz açısı (Sallanma/Bel kırma)
        govde_egim_acisi = self.calculate_gravity_angle_2d(omuz, kalca) if (
            vis["omuz"] and vis["kalca"]) else None
        kalca_diz_acisi = self.calculate_angle_2d(omuz, kalca, diz) if (
            vis["omuz"] and vis["kalca"] and vis["diz"]) else None

        # --- 2. PİVOTLAMA VE ÖLÇEKLEME (Pivot: Omuz, Ölçek: Gövde Boyu) ---
        if pose_landmarks[0].visibility > 0.3 and vis["omuz"]:
            burun_x = pose_landmarks[0].x * w
            yon = 1.0 if burun_x >= omuz[0] else -1.0
        else:
            yon = 1.0

        if vis["omuz"] and vis["kalca"]:
            govde_boyu = float(np.linalg.norm(kalca - omuz))
            pivot = omuz
        else:
            govde_boyu = None
            pivot = None

        hedef_noktalar = {
            "dirsek": dirsek if vis["dirsek"] else None,
            "bilek": bilek if vis["bilek"] else None,
            "parmak": parmak if vis["parmak"] else None,
            "kalca": kalca if vis["kalca"] else None,  # Ölçek gövde_boyu olduğu için bu otomatik birim vektördür
            "diz": diz if vis["diz"] else None,
        }

        norm_pts = self.normalize_points_by_pivot(
            points_dict=hedef_noktalar,
            pivot_point=pivot,
            scale_distance=govde_boyu,
            x_direction=yon
        )

        # --- 3. ML & LSTM+CNN İÇİN TOPLAM 15 FEATURE ---
        features = {
            "bilek_acisi": float(bilek_acisi) if bilek_acisi is not None else None,
            "biceps_acisi": float(biceps_acisi) if biceps_acisi is not None else None,
            "yercekimi_acisi": float(yercekimi_acisi) if yercekimi_acisi is not None else None,
            "govde_egim_acisi": float(govde_egim_acisi) if govde_egim_acisi is not None else None,
            "kalca_diz_acisi": float(kalca_diz_acisi) if kalca_diz_acisi is not None else None,
            "dirsek_x": norm_pts["dirsek"][0] if norm_pts["dirsek"] else None,
            "dirsek_y": norm_pts["dirsek"][1] if norm_pts["dirsek"] else None,
            "bilek_x": norm_pts["bilek"][0] if norm_pts["bilek"] else None,
            "bilek_y": norm_pts["bilek"][1] if norm_pts["bilek"] else None,
            "parmak_x": norm_pts["parmak"][0] if norm_pts["parmak"] else None,
            "parmak_y": norm_pts["parmak"][1] if norm_pts["parmak"] else None,
            "kalca_x": norm_pts["kalca"][0] if norm_pts["kalca"] else None,
            "kalca_y": norm_pts["kalca"][1] if norm_pts["kalca"] else None,
            "diz_x": norm_pts["diz"][0] if norm_pts["diz"] else None,
            "diz_y": norm_pts["diz"][1] if norm_pts["diz"] else None,
        }

        noktalar_px = {
            "omuz": (int(omuz[0]), int(omuz[1])),
            "dirsek": (int(dirsek[0]), int(dirsek[1])),
            "bilek": (int(bilek[0]), int(bilek[1])),
            "parmak": (int(parmak[0]), int(parmak[1])),
            "kalca": (int(kalca[0]), int(kalca[1])),
            "diz": (int(diz[0]), int(diz[1])),
        }

        return features, noktalar_px, vis