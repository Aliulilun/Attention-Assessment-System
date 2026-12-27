import ssl
ssl._create_default_https_context = ssl._create_unverified_context

import os
import sys
import cv2
import gc
import math  # 🌟 新增（A2）：射線長度上限需要計算畫面對角線與向量正規化
import traceback
import numpy as np 
import subprocess # 保留功能：用於呼叫 FFmpeg 進行音軌縫合
import yaml       # 保留功能：用於讀取配置文件
from collections import deque  # 🌟 新增：視線射線時間平滑用

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

from modules.speech import SpeechTrigger
from modules.signboard import SignboardTracker
from modules.models_manager import ModelManager
from modules.interaction import InteractionEngine
from modules.scoring_engine import ScoringEngine

# 視線估計模組與視覺化工具
from modules.gaze_estimation import GazeEstimationPipeline  
from modules.gaze_estimation.visualization import draw_gaze_with_face_box  

# 導入時序有限狀態機管理員
from modules.gaze_estimation.state_manager import GazeFSMManager

# 🌟 A4 修正（2026-09-15）：導入視線遲滯追蹤器
from modules.gaze_hold import GazeHoldTracker

# ==========================================
# 🌟 視線-物體交集判定函數 (Ray Casting)
# ==========================================
def ray_intersects_box(origin, dir_vec, box, max_t=None):
    """Ray-AABB 碰撞檢測。

    🌟 新增（A2）：max_t 限制射線有效長度（像素；呼叫端須傳入單位方向向量）。
    原本射線無限長——只要方向大致對，目標在畫面另一端也算命中。
    A1 把 TH 的判定框從「畫面左 35% 滿版長條」換成小小的頭部框之後，
    無限長射線會讓遠處的小框更容易被亂掃到，兩者必須一起修。
    （modules/interaction.py 的指向射線早在 P0-3 就補了同樣的上限。）
    """
    ox, oy = origin
    dx, dy = dir_vec
    x1, y1, x2, y2 = box

    dx = dx if dx != 0 else 1e-5
    dy = dy if dy != 0 else 1e-5

    tx1 = (x1 - ox) / dx
    tx2 = (x2 - ox) / dx
    ty1 = (y1 - oy) / dy
    ty2 = (y2 - oy) / dy

    tmin = max(min(tx1, tx2), min(ty1, ty2))
    tmax = min(max(tx1, tx2), max(ty1, ty2))

    if max_t is not None:
        tmax = min(tmax, max_t)

    return tmax >= max(0, tmin)

def is_gazing_at_box(gaze_result, object_bbox, max_t=None):
    if not gaze_result or not gaze_result.get('success'):
        return False

    left_eye = gaze_result.get('left_eye')
    right_eye = gaze_result.get('right_eye')
    if left_eye is None or right_eye is None: return False

    eye_center = ((left_eye[0] + right_eye[0]) / 2, (left_eye[1] + right_eye[1]) / 2)
    gaze_vector = gaze_result['gaze_vector']
    direction = (gaze_vector[0], gaze_vector[1])

    # 🌟 A2：max_t 以像素為單位，方向向量必須先正規化才有意義
    if max_t is not None:
        _n = math.hypot(direction[0], direction[1])
        if _n < 1e-9:
            return False
        direction = (direction[0] / _n, direction[1] / _n)

    return ray_intersects_box(eye_center, direction, object_bbox, max_t=max_t)

def check_gaze_on_objects(gaze_result, yolo_boxes):
    for box in yolo_boxes:
        if is_gazing_at_box(gaze_result, box): return True
    return False

def expand_box(box, ratio=0.10):
    """🌟 新增：命中測試用的框外擴。
    YOLO 框每幀會抖動、視線射線擦框緣時會一幀中一幀不中，
    外擴 10% 給判定留容差（只影響命中測試，不影響畫面上的框）。"""
    x1, y1, x2, y2 = box
    mx = (x2 - x1) * ratio
    my = (y2 - y1) * ratio
    return (x1 - mx, y1 - my, x2 + mx, y2 + my)


# ==========================================
# ★ 1. 基本設定與路徑
# ==========================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# 載入 YAML 設定檔 (若沒有檔案也不會報錯)
CONFIG_PATH = os.path.join(BASE_DIR, 'config.yaml')
try:
    with open(CONFIG_PATH, 'r', encoding='utf-8') as f:
        CONFIG = yaml.safe_load(f)
    print(f">>> [系統] 成功載入配置文件: {CONFIG_PATH}")
except FileNotFoundError:
    CONFIG = {}

_default_video = CONFIG.get('video', {}).get('input_path', 'video/61.mp4')
VIDEO_DIR = os.path.join(BASE_DIR, 'video')

def _resolve_video_input(video_input):
    """將使用者輸入的影片編號轉成完整路徑；空輸入回傳 None。"""
    if not video_input:
        return None
    video_filename = video_input if video_input.lower().endswith('.mp4') else f'{video_input}.mp4'
    return os.path.join(VIDEO_DIR, video_filename)

def _auto_pick_video():
    """兩次輸入都失敗時的保底選擇：優先用設定檔預設影片，否則挑 video/ 底下第一支 mp4。"""
    default_path = os.path.join(BASE_DIR, _default_video)
    if os.path.exists(default_path):
        return default_path
    if os.path.isdir(VIDEO_DIR):
        for name in sorted(os.listdir(VIDEO_DIR)):
            if name.lower().endswith('.mp4'):
                return os.path.join(VIDEO_DIR, name)
    return default_path

VIDEO_PATH = None
for _attempt in range(2):
    _video_input = input(f">>> 請輸入要分析的影片編號（直接按 Enter 使用預設 {_default_video}）：").strip()
    _candidate = _resolve_video_input(_video_input)
    if _candidate is None:
        print(">>> 未輸入影片編號。")
    elif os.path.exists(_candidate):
        VIDEO_PATH = _candidate
        break
    else:
        print(f">>> 找不到影片：{_candidate}")
    if _attempt == 0:
        print(">>> 請再輸入一次：")

if VIDEO_PATH is None:
    VIDEO_PATH = _auto_pick_video()
    print(f">>> 兩次輸入皆失敗，已自動選擇影片：{VIDEO_PATH}")
MODEL_DIR = os.path.join(BASE_DIR, 'model')
OUTPUT_DIR = os.path.join(BASE_DIR, 'output')

if not os.path.exists(OUTPUT_DIR):
    os.makedirs(OUTPUT_DIR)
    
TEMP_VIDEO_PATH = os.path.join(OUTPUT_DIR, 'temp_no_audio_1to14_5.mp4')
OUTPUT_VIDEO_PATH = os.path.join(OUTPUT_DIR, 'output_result_final_1to14_5.mp4')
EVENT_LOG_PATH = os.path.join(OUTPUT_DIR, 'event_record_1to14_5.txt')

# 採用 main.py 升級後的版本參數
SCORING_VERSION = '1-14_ABSOLUTE_TEXT_V12_EXPANDED'


def main():
    print("==================================================")
    print("🚀 多模態 AI 互動行為分析系統 (狀態機盲追蹤 + 1-14無縫全通版)...")
    print("==================================================")
    print(f">>> [評分系統] Scoring Version: {SCORING_VERSION}")

    if not os.path.exists(VIDEO_PATH):
        sys.exit(f"❌ 錯誤：找不到影片：{VIDEO_PATH}")

    # --- 系統初始化 ---
    print("\n>>> [系統] 正在啟動聽覺模組與讀取時間軸...")
    
    # 🌟 採用 main.py 全字典字庫
    # 🌟 修改：移除 "怪聲", "嗶", "逼", "[聲音]"
    #          這些是「聲音符號」而非口說詞語，留著會讓 Whisper 音效記號被當關鍵字觸發。
    #          Stage 7→8 怪聲觸發改由 noise.wav 模板比對（is_in_noise_window）負責。
    speech = SpeechTrigger(
        video_path=VIDEO_PATH,
        output_dir=OUTPUT_DIR,
        keywords=["開始", "321", "三二一", "準備", "你看", "小朋友", "看這裡", "準備囉", "機器人", "放煙火", "煙火", "放烟火", "烟火", "三", "畫一幅", "画一幅", "画1幅", "畫", "画", "畫好了", "画好了", "特別的畫"],
        noise_sample_path=os.path.join(MODEL_DIR, 'noisesample', 'noise.wav')
    )
    trigger_windows = speech.get_trigger_windows()
    
    scoring = ScoringEngine(
        cache_path=speech.cache_path,
        scoring_version=SCORING_VERSION,
        video_path=VIDEO_PATH,
    )

    # 💡 只有 1~7 階段允許透過牌子偵測 (main.py 設定)
    sign_tracker = SignboardTracker(allowlist='1234567')
    
    print(">>> [系統] 正在為 OCR 引擎暖機，消除硬體啟動延遲...")
    dummy_img = np.zeros((100, 100, 3), dtype=np.uint8)
    sign_tracker.reader.readtext(dummy_img) 

    # 模型大腦：負責自動切換各階段的各式模型
    # 🌟 修改：傳入 Stage5 氣球彩度過濾門檻（config.yaml 的 object_detection 區塊）
    _obj_cfg = CONFIG.get('object_detection', {}) if isinstance(CONFIG, dict) else {}
    model_manager = ModelManager(
        model_dir=MODEL_DIR,
        stage5_min_colorful_ratio=_obj_cfg.get('stage5_min_colorful_ratio', 0.12),
    )
    pose_path = os.path.join(MODEL_DIR, 'yolo11n-pose.pt')
    hand_path = os.path.join(MODEL_DIR, 'gaze', 'hand_landmarker.task')
    interaction = InteractionEngine(pose_model_path=pose_path, hand_model_path=hand_path, sma_window=5)

    print(">>> [系統] 正在啟動視線估計模組與時序狀態機...")
    gaze_config = CONFIG.get('gaze_estimation', {})
    gaze_pipeline = GazeEstimationPipeline(config=gaze_config)
    # ⚠️ A7 實驗紀錄：曾改為 max_hold_frames=10，實測對 TB/TH 無任何可觀察
    #    影響（TB 時間戳一秒不差），已還原為 30。詳見 scoring_engine.py 內
    #    TB 計次處的實驗紀錄。
    fsm = GazeFSMManager(history_len=5, max_hold_frames=30)

    # --- 影片串流設定 ---
    cap = cv2.VideoCapture(VIDEO_PATH)
    if not cap.isOpened(): sys.exit("❌ 無法開啟影片")
    
    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    out = cv2.VideoWriter(TEMP_VIDEO_PATH, cv2.VideoWriter_fourcc(*'mp4v'), fps, (frame_w, frame_h))

    success, first_frame = cap.read()
    if success:
        if os.environ.get('BATCH_AUTO_ROI') == '1':
            sign_tracker.initialize_roi_auto(first_frame)
        else:
            sign_tracker.initialize_roi(first_frame)
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    cv2.namedWindow("Multi-Modal AI System Preview", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Multi-Modal AI System Preview", 1280, 720)

    frame_count = 0
    current_stage = 0
    event_logs = scoring.event_logs

    # 🌟 新增：Stage 11/12 近端物品「固定 ROI 框」
    # 原理：桌面近端物品位置固定，不依賴 YOLO 偵測，改用硬寫比例框直接覆蓋桌面範圍。
    # 座標以幀寬高的比例定義，適配任意解析度。
    # 如需調整框位：修改下方四個比例值（0.0~1.0），重新執行即可。
    #   LEFT_RATIO  = 左邊界 / 幀寬   RIGHT_RATIO = 右邊界 / 幀寬
    #   TOP_RATIO   = 上邊界 / 幀高   BOT_RATIO   = 下邊界 / 幀高
    FIXED_ROI_11_12_LEFT  = 0.0    # ← 桌面左界 (畫面最左)
    FIXED_ROI_11_12_RIGHT = 1.0    # ← 桌面右界 (畫面最右)
    FIXED_ROI_11_12_TOP   = 0.45   # ← 桌面上界 (涵蓋畫面下半部，確保右側較高處的物件進入搜尋範圍)
    FIXED_ROI_11_12_BOT   = 1.0    # ← 桌面下界 (畫面底部)
    fixed_roi_11_12 = (
        int(frame_w * FIXED_ROI_11_12_LEFT),
        int(frame_h * FIXED_ROI_11_12_TOP),
        int(frame_w * FIXED_ROI_11_12_RIGHT),
        int(frame_h * FIXED_ROI_11_12_BOT),
    )
    locked_boxes_11_12 = {}  # {stage_num: [box_list]} — 永久鎖定：一旦偵測到就不再更新

    # 場地界線：左側 35% 區域視為施測者區
    # ⚠️ A1 之後，TESTER_ZONE_BBOX 只在「拿不到施測者頭部框」時當退路使用
    divider_x = int(frame_w * 0.35)
    TESTER_ZONE_BBOX = [0, 0, divider_x, frame_h]

    # 🌟 新增（A2）：視線射線的最大有效長度 = 0.6 × 畫面對角線
    # 與 modules/interaction.py 的 P0-3（指向射線）採同一個係數
    MAX_GAZE_RAY_LEN = 0.6 * math.hypot(frame_w, frame_h)

    # 🌟 新增（A1）：TH 判定用的施測者頭部框外擴比例
    #   0.0 = 只用頭部框本身（最嚴格）；0.3 = 各邊外擴 30%（目前值）
    # ⚠️ 2026-09-14 教訓：第一版用 0.8，施測者靠近鏡頭時框大到吃掉
    # 畫面左半邊，造成 Stage 1/2 假陽性暴增。
    # 對【判定框】而言「保守」的方向是小、不是大。
    #
    # 🌟 A1 再調校（2026-09-16）：0.3 太嚴格，經隔離診斷確認是 104-S7、
    # 82-S1、86-S2 三處 TH 消失的根本原因（頭部框每幀都算得出來，
    # 但涵蓋不到視線射線實際指向的位置）。改成 0.6，已在 hurry/main.py
    # 驗證：82-S1 恢復、42/52 的 Stage 3 已知假陽性沒有惡化；
    # 104-S7、86-S2 仍未恢復。
    #
    # 🌟 A1 三度調校（2026-09-16，診斷 8+9）：進一步逐幀記錄後發現
    # 剩餘的 49-S8、82-S8、86-S2、90-S4、104-S7 五處要分兩類看：
    #   - 49-S8、82-S8、90-S4：角度門檻（pitch/yaw）本來就常常通過，
    #     純粹是框太小接不到已經對準的射線，事後重算證實放大到 1.0
    #     倍能救回過半未命中幀（49: 66%、82: 55%、90: 100%）。
    #   - 86-S2、104-S7：問題根本不在框大小——這兩處絕大多數幀
    #     （86: 99.2%、104: 98.4%）連角度門檻本身都過不了，框再怎麼
    #     放大都無關，是視線估計模型的方向準確度問題，不是本次
    #     參數調校能解決的範圍（見問題清單 1-5）。
    # 因此把 0.6 調到 1.0（面積約 9 倍，超過 v1 那次造成假陽性暴增的
    # 0.8=6.76 倍——但 v1 當時角度門檻還沒加進去，這次是在角度門檻
    # 已存在、且已證實能擋掉方向錯誤的假命中之後才調整，風險性質
    # 不同）。
    #
    # 🌟 診斷 10 實測結果（2026-09-16，已定案）：8 支影片完整驗證
    # 通過——49-S8、82-S8、86-S2 三處修復成功（86-S2 是預期外的額外
    # 修復），無新增假陽性（64-S1 正確維持被抑制）。90-S4、104-S7
    # 如預期仍未修復，證實是視線角度估計模型本身的準確度問題，
    # 超出框大小這個機制的能力範圍。完整驗證數據見
    # release/app/.superpowers/sdd/2026-09-15-scoring-engine-fixes/
    # diagnostics/diag10_expand10_validation_result.md。
    TESTER_HEAD_EXPAND = 1.0

    # 🌟 迴圈外：視線容錯快取與計數器（推論與繪圖分離用）
    last_valid_gaze = None        # 只存 success=True 的最近一筆視線結果
    gaze_fallback_counter = 0     # 連續失敗幀數計數器
    MAX_GAZE_FALLBACK = 3         # 🌟 A6 修正（2026-09-15）：原值 5 高於視線報告建議的 2~3，
                                  # 縮短容忍幀數以減少閃爍容忍期間吃到錯誤視線的機會

    # ==================================================
    # 🌟 新增：視線「命中判定」防閃爍三件套
    # 根因：判定是逐幀原始射線相交，視線向量每幀抖動幾度 +
    #       YOLO 框抖動/掉偵測，射線擦框緣時就一幀中一幀不中。
    # 1. gaze_ray_history：對眼睛中心與視線向量做 5 幀滑動平均
    # 2. GAZE_BOX_MARGIN：命中測試時物品框外擴 10% 容差
    # 3. GAZE_HIT_HOLD_FRAMES：命中遲滯——立即亮起、
    #    連續 10 幀（約 0.33s）沒命中才熄滅，橋接短暫漏判
    # ==================================================
    gaze_ray_history = deque(maxlen=5)   # (left_eye, right_eye, gaze_vector)
    GAZE_BOX_MARGIN = 0.10
    GAZE_HIT_HOLD_FRAMES = 10
    # 🌟 A4 修正（2026-09-15）：改用 GazeHoldTracker，讓「看物品」與「看施測者」
    # 兩側的遲滯互相打斷，避免同一時間戳被同時判定成立（見 modules/gaze_hold.py）
    gaze_hold_tracker = GazeHoldTracker(hold_frames=GAZE_HIT_HOLD_FRAMES)

    print("\n>>> [系統] 開始進入主分析迴圈...")
    try:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret: break
                
            frame_count += 1
            current_time_sec = frame_count / fps
            is_in_trigger_window = speech.is_in_window(current_time_sec, trigger_windows)

            # 🌟 推論與繪圖分離：推論全用 frame（乾淨原始幀），繪圖全用 display_frame
            display_frame = frame.copy()

            # ==================================================
            # 1. 🌟 階段判定大腦 (OCR vs 絕對時間軸 vs 聽覺代償)
            # ==================================================
            # A. 視覺判斷 (OCR) - 限定 1~7
            if current_stage < 8:
                detected_stage = sign_tracker.detect_stage(frame)
                if detected_stage is not None and detected_stage <= 7:
                    if detected_stage != current_stage:
                        scoring.handle_stage_change(current_stage, detected_stage, current_time_sec)
                        gaze_hold_tracker.reset()  # 🌟 A5 修正：避免上一關最後的遲滯狀態帶進新階段
                        current_stage = detected_stage

            # B. 絕對時間軸推進 (自動對齊 ScoringEngine 設定)
            expected_stage = current_stage
            if hasattr(scoring, 'stage_start_times'):
                for s_idx in sorted(scoring.stage_start_times.keys()):
                    if current_time_sec >= scoring.stage_start_times[s_idx]:
                        if s_idx > expected_stage: 
                            expected_stage = s_idx
                            
            if expected_stage > current_stage:
                print(f"\n>>> [時間軸推進] {current_time_sec:.1f}s 系統強制推進至 第 {expected_stage} 階段")
                scoring.handle_stage_change(current_stage, expected_stage, current_time_sec)
                gaze_hold_tracker.reset()  # 🌟 A5 修正：避免上一關最後的遲滯狀態帶進新階段
                current_stage = expected_stage

            # C. 聽覺代償機制 (階段 7 -> 8)
            # 🌟 修改：怪聲觸發改為 noise.wav 模板比對命中（is_in_noise_window），
            #          不再依賴 Whisper 關鍵字（[聲音]/嗶/逼），避免音效符號誤觸發
            if current_stage == 7:
                if speech.is_in_noise_window(current_time_sec):
                    print(f"\n>>> [Voice Override] {current_time_sec:.1f}s noise.wav 命中，代償啟動！切換至階段 8")
                    event_logs.append(f"[{current_time_sec:.1f}s] 聽覺代償：noise.wav 命中，強制切換至第 8 階段")
                    sign_tracker.force_stage(8)
                    if hasattr(scoring, 'handle_stage_override'):
                        scoring.handle_stage_override(current_stage, 8, current_time_sec)
                    else:
                        scoring.handle_stage_change(current_stage, 8, current_time_sec)
                    gaze_hold_tracker.reset()  # 🌟 A5 修正：避免上一關最後的遲滯狀態帶進新階段
                    current_stage = 8

            sign_tracker.draw_boxes(display_frame, current_stage)

            # ==================================================
            # 2. 視覺偵測 (YOLO) 與模型派發
            # ==================================================
            child_is_pointing_hit = False
            yolo_boxes = []  
            robot_boxes = []
            
            try:
                if current_stage > 0:

                    # 🌟 Stage 11/12：在固定 ROI 範圍內裁切畫面後再跑 YOLO
                    # 固定框只是「搜尋範圍」，YOLO 在裁切區域內偵測到的才是真正的物品框
                    if current_stage in [11, 12]:
                        rx1, ry1, rx2, ry2 = fixed_roi_11_12

                        # 視覺化：黃色框顯示搜尋範圍
                        cv2.rectangle(display_frame, (rx1, ry1), (rx2, ry2), (255, 200, 0), 2)
                        cv2.putText(display_frame, f"Search ROI (Stage {current_stage})",
                                    (rx1 + 5, ry1 + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 200, 0), 2)

                        if current_stage in locked_boxes_11_12:
                            # ✅ 已鎖定：直接用鎖定的框，完全跳過 YOLO
                            yolo_boxes = locked_boxes_11_12[current_stage]
                        else:
                            # 尚未鎖定：裁切 ROI 後跑 YOLO
                            roi_crop = frame[ry1:ry2, rx1:rx2]
                            roi_result = model_manager.detect_objects(roi_crop, stage=current_stage)
                            if isinstance(roi_result, tuple) and len(roi_result) == 2:
                                roi_boxes, robot_boxes = roi_result
                            else:
                                roi_boxes = roi_result

                            # 座標轉回原始幀空間
                            yolo_boxes = [(x1 + rx1, y1 + ry1, x2 + rx1, y2 + ry1)
                                          for (x1, y1, x2, y2) in roi_boxes]

                            # 🔒 一旦偵測到就永久鎖定，後續幀不再執行 YOLO
                            if len(yolo_boxes) > 0:
                                locked_boxes_11_12[current_stage] = list(yolo_boxes)
                                print(f">>> [Stage {current_stage}] 🔒 目標物已鎖定：{yolo_boxes}")

                        # 機器人框對完整幀另外取（不受 ROI 限制）
                        full_result = model_manager.detect_objects(frame, stage=current_stage)
                        if isinstance(full_result, tuple) and len(full_result) == 2:
                            _, robot_boxes = full_result

                    else:
                        # 其他階段：正常對完整幀偵測
                        detect_result = model_manager.detect_objects(frame, stage=current_stage)
                        if current_stage >= 9 and isinstance(detect_result, tuple) and len(detect_result) == 2:
                            yolo_boxes, robot_boxes = detect_result
                        else:
                            yolo_boxes = detect_result

                    # 🌟 視覺化：YOLO 偵測到的目標物品（鎖定=青色粗框 / 一般=綠色細框）
                    is_locked_box = current_stage in locked_boxes_11_12
                    box_color = (0, 255, 255) if is_locked_box else (0, 255, 0)
                    box_thick = 3 if is_locked_box else 2
                    for box in yolo_boxes:
                        bx1, by1, bx2, by2 = map(int, box)
                        cv2.rectangle(display_frame, (bx1, by1), (bx2, by2), box_color, box_thick)
                        if current_stage in [9, 10]:
                            label = f"Tablet (Stage {current_stage})"
                        elif is_locked_box:
                            label = f"LOCKED (Stage {current_stage})"
                        else:
                            label = f"Target (Stage {current_stage})"
                        cv2.putText(display_frame, label, (bx1, by1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, box_color, 2)

                    # 🌟 視覺化回饋：將「機器人」畫上橘色專屬追蹤框
                    for box in robot_boxes:
                        bx1, by1, bx2, by2 = map(int, box)
                        cv2.rectangle(display_frame, (bx1, by1), (bx2, by2), (0, 165, 255), 2) # 橘色框
                        cv2.putText(display_frame, "Robot", (bx1, by1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 165, 255), 2)

                    # 🌟 修改（P6-5）：推論吃乾淨的 frame，骨架/射線畫在 display_frame。
                    #    原本傳 display_frame 進去推論，但它此時已畫上牌子框、
                    #    目標框與標籤，並不是乾淨複本。frame 不會被修改，後續推論照常使用。
                    child_is_pointing_hit = interaction.analyze_interaction(
                        frame, yolo_boxes, draw_frame=display_frame)
            except Exception as e:
                if frame_count % 100 == 0:
                    print(f"⚠️ 偵測跳過 (Frame {frame_count}): {e}")

            # 🌟 修改（P0-2）：Stage 8 指向特規——怪聲題沒有目標物，
            # 改用嚴格版旗標 last_child_pointing_stable：
            # 需連續 >= S8_MIN_DWELL_FRAMES 幀（≈0.33s）且方向偏差 < 25°，
            # 排除幼兒驚訝抬手 / 遮耳 / 隨機掃動等非指向動作。
            if current_stage == 8 and interaction.last_child_pointing_stable:
                child_is_pointing_hit = True

            # ==================================================
            # 3. 👁️ 視線估計（推論用乾淨 frame，結果快取防閃爍）
            # ==================================================
            child_is_gazing_at = False
            child_is_gazing_at_tester = False
            face_result_for_fsm = None
            pose_result_for_fsm = None

            if is_in_trigger_window or current_stage > 0:
                try:
                    gaze_result = gaze_pipeline.estimate(frame)  # 🌟 推論用乾淨 frame

                    if gaze_result and gaze_result.get('success'):
                        # 🌟 成功：更新容錯快取，歸零計數器
                        last_valid_gaze = gaze_result
                        gaze_fallback_counter = 0
                    elif gaze_result:
                        # 🌟 失敗（YOLO 有頭但 MediaPipe 失效）：計數超限才清空快取
                        gaze_fallback_counter += 1
                        if gaze_fallback_counter > MAX_GAZE_FALLBACK:
                            last_valid_gaze = None
                            gaze_ray_history.clear()  # 🌟 視線真正丟失：清空射線平滑歷史，避免重新偵測時混到舊位置
                        if 'face_result' in gaze_result:
                            face_result_for_fsm = gaze_result['face_result']
                    else:
                        gaze_fallback_counter += 1
                        if gaze_fallback_counter > MAX_GAZE_FALLBACK:
                            last_valid_gaze = None
                            gaze_ray_history.clear()  # 🌟 同上
                except Exception as e:
                    if frame_count % 100 == 0:
                        print(f"⚠️ 視線估計跳過 (Frame {frame_count}): {e}")

            # 🌟 使用快取結果（防閃爍）：gaze 短暫失敗時保持上一幀的箭頭與判定
            active_gaze = last_valid_gaze

            raw_gaze_obj = False       # 🌟 本幀原始命中（平滑射線 + 容差框）
            raw_gaze_tester = False
            gazed_obj_boxes = []       # 🌟 本幀被注視的物品框（供繪圖用）
            gazed_robot_boxes = []
            gazed_tester_box = None    # 🌟 新增（A1）：本幀採用的施測者頭部框（供繪圖用）
            smoothed_gaze = active_gaze

            if active_gaze and active_gaze.get('success'):
                pitch_deg = active_gaze['gaze_angles_deg'][0]
                yaw_deg   = active_gaze['gaze_angles_deg'][1]

                # ─── 🌟 視線射線 5 幀滑動平均（消除逐幀角度抖動）───
                _le = active_gaze.get('left_eye')
                _re = active_gaze.get('right_eye')
                _gv = active_gaze.get('gaze_vector')
                if _le is not None and _re is not None and _gv is not None:
                    gaze_ray_history.append((np.array(_le, dtype=float),
                                             np.array(_re, dtype=float),
                                             np.array(_gv, dtype=float)))
                if len(gaze_ray_history) > 0:
                    smoothed_gaze = dict(active_gaze)
                    smoothed_gaze['left_eye']    = tuple(np.mean([h[0] for h in gaze_ray_history], axis=0))
                    smoothed_gaze['right_eye']   = tuple(np.mean([h[1] for h in gaze_ray_history], axis=0))
                    smoothed_gaze['gaze_vector'] = tuple(np.mean([h[2] for h in gaze_ray_history], axis=0))

                # ─── 射線碰撞判定（平滑射線 + 外擴容差框）───
                if current_stage > 0 and len(yolo_boxes) > 0:
                    for box in yolo_boxes:
                        # 🌟 A2：TB 也套用同一條射線長度上限，保持判定一致
                        if is_gazing_at_box(smoothed_gaze, expand_box(box, GAZE_BOX_MARGIN),
                                            max_t=MAX_GAZE_RAY_LEN):
                            gazed_obj_boxes.append(box)
                    raw_gaze_obj = len(gazed_obj_boxes) > 0

                # ─── TH 判定（純計算）───
                if current_stage >= 9:
                    for box in robot_boxes:
                        if is_gazing_at_box(smoothed_gaze, expand_box(box, GAZE_BOX_MARGIN),
                                            max_t=MAX_GAZE_RAY_LEN):
                            gazed_robot_boxes.append(box)
                    raw_gaze_tester = len(gazed_robot_boxes) > 0
                else:
                    # ============================================================
                    # 🌟 修改（A1）：改用施測者「頭部框」判定 TH
                    #
                    # 舊做法拿 TESTER_ZONE_BBOX（畫面左 35% 滿版長條）做射線
                    # 相交測試。兒童眼睛在畫面右側，視線只要有負的 x 分量，
                    # 射線必定與該框相交——框測試恆為真，真正生效的只有
                    # pitch > -5 且 yaw > 10 兩個角度門檻。這是對照表中
                    # TH 假陽性 122 筆的結構性來源。
                    #
                    # 新做法：用 YOLO-Pose 的鼻/眼/耳關鍵點推出施測者頭部框
                    # （interaction.last_tester_head_box），外擴
                    # TESTER_HEAD_EXPAND 當容差後相交測試，並套用 A2 的
                    # 射線長度上限。社會性參照在臨床上看的就是「臉」。
                    #
                    # 退路：頭部框取不到時退回舊行為，避免整關 TH 直接消失。
                    # ============================================================
                    _tester_head = getattr(interaction, "last_tester_head_box", None)
                    if _tester_head is not None:
                        gazed_tester_box = expand_box(_tester_head, TESTER_HEAD_EXPAND)
                        # ⚠️ 角度門檻必須保留（2026-09-14 實測教訓）
                        # 第一版 A1 把 pitch/yaw 門檻拿掉，結果 TH 精確率
                        # 84.5% → 77.9%、假陽性 13 → 21。
                        # 頭部框負責「位置」、角度門檻負責「方向」，兩者互補。
                        if is_gazing_at_box(smoothed_gaze, gazed_tester_box,
                                            max_t=MAX_GAZE_RAY_LEN):
                            if pitch_deg > -5 and yaw_deg > 10:
                                raw_gaze_tester = True
                    else:
                        if is_gazing_at_box(smoothed_gaze, TESTER_ZONE_BBOX):
                            if pitch_deg > -5 and yaw_deg > 10:
                                raw_gaze_tester = True

                # ─── FSM 資料封裝 ───
                face_result_for_fsm = {
                    'yolo_head_bbox': active_gaze.get('yolo_head_bbox'),
                    'num_landmarks': active_gaze.get('num_landmarks', 468)
                }
                pose_result_for_fsm = {'success': True, 'euler_angles': active_gaze.get('head_pose')}

            # ==================================================
            # 🌟 命中遲滯：立即亮起、延遲熄滅
            # 射線擦框緣或 YOLO 短暫掉框造成的單幀漏判會被橋接，
            # 只有連續 GAZE_HIT_HOLD_FRAMES 幀真的沒命中才判定移開視線。
            # 開始時間不延遲 → TB/TH 反應時間（RT）不受影響。
            # ==================================================
            child_is_gazing_at, child_is_gazing_at_tester = gaze_hold_tracker.update(
                raw_gaze_obj, raw_gaze_tester
            )

            # ==================================================
            # 🎨 繪圖區：視線箭頭、命中框（全畫在 display_frame）
            # ==================================================
            if active_gaze and active_gaze.get('success'):
                face_bbox   = active_gaze.get('face_bbox')
                pitch_rad   = active_gaze['gaze_angles'][0]
                yaw_rad     = active_gaze['gaze_angles'][1]
                gaze_vector = active_gaze['gaze_vector']
                left_eye    = active_gaze.get('left_eye')
                right_eye   = active_gaze.get('right_eye')
                confidence  = active_gaze.get('confidence', 0.0)

                if face_bbox is not None:
                    display_frame = draw_gaze_with_face_box(
                        display_frame, face_bbox, pitch_rad, yaw_rad,
                        gaze_vector=gaze_vector, left_eye=left_eye, right_eye=right_eye,
                        confidence=confidence, show_angles=True,
                        show_direction_label=False, show_gaze_vector=True, bbox_format='xyxy'
                    )

                # 命中物體標記（GAZING!）
                # 🌟 修改：改用判定區算好的 gazed_obj_boxes（平滑射線 + 容差框），
                # 與指示燈完全同步，不再重複做原始射線測試造成畫面閃爍
                if child_is_gazing_at:
                    for box in gazed_obj_boxes:
                        cv2.rectangle(display_frame, (int(box[0]), int(box[1])), (int(box[2]), int(box[3])), (0, 255, 255), 5)
                        cv2.putText(display_frame, "GAZING!", (int(box[0]), int(box[1])-15), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

                # TH 視覺化
                if current_stage >= 9 and child_is_gazing_at_tester:
                    for box in gazed_robot_boxes:
                        cv2.rectangle(display_frame, (int(box[0]), int(box[1])), (int(box[2]), int(box[3])), (0, 0, 255), 4)
                        cv2.putText(display_frame, "GAZING AT ROBOT (TH)!", (int(box[0]), int(box[1])-35), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                elif current_stage < 9 and child_is_gazing_at_tester:
                    # 🌟 修改（A1）：命中頭部框就畫頭部框，看得出判定依據；
                    # 走退路（頭部框取不到）時才畫回原本的整條 TESTER ZONE
                    if gazed_tester_box is not None:
                        _tx1, _ty1, _tx2, _ty2 = [int(v) for v in gazed_tester_box]
                        cv2.rectangle(display_frame, (_tx1, _ty1), (_tx2, _ty2), (0, 0, 0), 3)
                        cv2.putText(
                            display_frame, "GAZING AT TESTER!",
                            (_tx1, max(_ty1 - 10, 20)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2
                        )
                    else:
                        cv2.rectangle(
                            display_frame,
                            (TESTER_ZONE_BBOX[0], TESTER_ZONE_BBOX[1]),
                            (TESTER_ZONE_BBOX[2], TESTER_ZONE_BBOX[3]),
                            (0, 0, 0), 3
                        )
                        cv2.putText(
                            display_frame, "GAZING AT TESTER! (zone fallback)",
                            (TESTER_ZONE_BBOX[0] + 250, TESTER_ZONE_BBOX[1] + 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2
                        )

            # 呼叫時序狀態機進行記憶更新
            fsm_target = fsm.update(face_result_for_fsm, pose_result_for_fsm)

            # 處理極端轉頭維持期的代償邏輯與紫色 UI 渲染
            if fsm.current_state == "EXTREME_TURNING":
                if current_stage in [3, 4] and fsm_target in ["LEFT_BACK_UPPER", "RIGHT_BACK_UPPER"]:
                    child_is_gazing_at = True

                if face_result_for_fsm is not None and face_result_for_fsm.get('yolo_head_bbox') is not None:
                    x1, y1, x2, y2 = map(int, face_result_for_fsm['yolo_head_bbox'])
                    cv2.rectangle(display_frame, (x1, y1), (x2, y2), (255, 0, 255), 2)
                    cv2.putText(display_frame, "YOLO Head Only", (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 255), 2)


            # ==================================================
            # 4. 📝 事件追蹤與紀錄檔寫入
            # ==================================================
            tester_gaze_angles = None
            if active_gaze and active_gaze.get('success'):
                tester_gaze_angles = (
                    active_gaze['gaze_angles_deg'][0],
                    active_gaze['gaze_angles_deg'][1],
                )

            scoring.update_frame(
                time_sec=current_time_sec,
                current_stage=current_stage,
                is_in_trigger_window=is_in_trigger_window,
                child_is_pointing_hit=child_is_pointing_hit,
                child_is_gazing_at=child_is_gazing_at,
                child_is_gazing_at_tester=child_is_gazing_at_tester,
                gaze_result=active_gaze,
                robot_rays=[], # 舊機器人射線已徹底拔除
                robot_boxes=robot_boxes,
                yolo_boxes=yolo_boxes,
                # 🌟 修改：計分引擎的 TH(robot_box) 原本用原始 is_gazing_at_box 重算，
                # 會繞過平滑與遲滯、再度閃爍。改為直接回傳主迴圈已穩定的判定結果。
                is_gazing_at_box_func=lambda _gaze, _box: child_is_gazing_at_tester,
                tester_gaze_angles=tester_gaze_angles,
            )


            # ==================================================
            # 5. 🖥️ 左上角 UI 資訊面板繪製
            # ==================================================
            c_text = (0, 255, 255)
            c_key = (0, 255, 0) if is_in_trigger_window else (150, 150, 150)
            c_hit = (0, 255, 0) if child_is_pointing_hit else (0, 0, 255)
            c_gaze = (0, 255, 0) if active_gaze and active_gaze.get('success') else (150, 150, 150)
            c_gazing = (0, 255, 255) if child_is_gazing_at else (0, 0, 255)

            cv2.putText(display_frame, f"Time:  {current_time_sec:.1f} s", (15, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, c_text, 2)
            cv2.putText(display_frame, f"Stage: {current_stage} (1-7 OCR / 8-14 Auto)", (15, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.8, c_text, 2)

            keyword_text = "YES (Active)" if is_in_trigger_window else "NO (Idle)"
            cv2.putText(display_frame, f"Keyword Detected: {keyword_text}", (15, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.8, c_key, 2)

            hit_text = "YES!" if child_is_pointing_hit else "NO"
            cv2.putText(display_frame, f"Child Pointing Hit: {hit_text}", (15, 145), cv2.FONT_HERSHEY_SIMPLEX, 0.8, c_hit, 2)

            if active_gaze and active_gaze.get('success'):
                pitch = active_gaze['gaze_angles_deg'][0]
                yaw = active_gaze['gaze_angles_deg'][1]
                cv2.putText(display_frame, f"Gaze: P={pitch:.1f} Y={yaw:.1f}", (15, 180), cv2.FONT_HERSHEY_SIMPLEX, 0.8, c_gaze, 2)
            else:
                status_str = f"Gaze: Blind Tracking ({fsm.current_state})" if fsm.current_state == "EXTREME_TURNING" else "Gaze: N/A"
                cv2.putText(display_frame, status_str, (15, 180), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 255), 2)

            gazing_text = "YES!" if child_is_gazing_at else "NO"
            cv2.putText(display_frame, f"Child Gazing At Object: {gazing_text}", (15, 215), cv2.FONT_HERSHEY_SIMPLEX, 0.8, c_gazing, 2)

            current_stage_gazing_count = scoring.stage_gazing_counts.get(current_stage, 0)
            score_text = f"Gazed stages {scoring.total_score} | S{current_stage} Hit {current_stage_gazing_count} | Total {scoring.total_gazing_events}"
            cv2.putText(display_frame, score_text, (15, 250), cv2.FONT_HERSHEY_SIMPLEX, 0.7, c_text, 2)

            # 保留 main_scoring 版進階的 Task 標記對照字典
            preview_label_map = {
                "怪聲": "Noise",
                "Stage 8 起始": "Stage8 Start",
                "機器人煙火秀": "Firework",
                "機指近物1": "Near1",
                "機指近物2": "Near2",
                "機指遠物1": "Far1",
                "機指遠物2": "Far2",
            }
            latest_record = scoring.trigger_event_records[-1] if scoring.trigger_event_records else None
            if latest_record:
                raw_label = latest_record.get("label", "Task")
                label = preview_label_map.get(raw_label, raw_label if raw_label.startswith("Stage") else raw_label)
                if latest_record.get("record_type") == "time":
                    task_text = f"Task {label} @ {latest_record['time']:.2f}s"
                else:
                    task_parts = [f"Task {label}", f"T0 {latest_record['t0']:.2f}"]
                    if latest_record.get("tb") is not None:
                        task_parts.append(f"TB {latest_record['tb']:.2f}")
                    if latest_record.get("th") is not None:
                        task_parts.append(f"TH {latest_record['th']:.2f}")
                    task_text = " | ".join(task_parts)
            else:
                task_text = "Task -"
            cv2.putText(display_frame, task_text, (15, 285), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

            # 6. 輸出與記憶體管理
            out.write(display_frame)
            cv2.imshow("Multi-Modal AI System Preview", display_frame)
            
            if frame_count % 100 == 0: gc.collect()
            
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'): break
            elif key == ord('r'):  
                current_stage = 0
                sign_tracker.current_stage = 0
                event_logs.append(f"[{current_time_sec:.1f}s] 手動重置階段為 0")

    except Exception as e:
        print(f"\n❌ [系統致命錯誤] 崩潰: {e}")
        traceback.print_exc()
    finally:
        print(f"\n>>> [系統] 正在匯出事件紀錄檔至 {EVENT_LOG_PATH} ...")
        scoring.write_report(EVENT_LOG_PATH)

        cap.release()
        if 'out' in locals() and out is not None: out.release()
        cv2.destroyAllWindows()
        
        # ==========================================
        # 🎵 7. 影音縫合階段 (Audio Muxing via FFmpeg)
        # ==========================================
        print("\n>>> [系統] 視覺畫面渲染完成，開始處理音軌縫合...")
        if os.path.exists(TEMP_VIDEO_PATH):
            ffmpeg_cmd = [
                'ffmpeg', '-y', 
                '-i', TEMP_VIDEO_PATH,
                '-i', VIDEO_PATH,
                '-c:v', 'copy',
                '-c:a', 'aac',
                '-map', '0:v:0',
                '-map', '1:a:0',
                '-shortest', 
                OUTPUT_VIDEO_PATH
            ]
            
            try:
                print(f">>> [系統] 正在使用 FFmpeg 將聲音縫合回影片，這只要幾秒鐘...")
                subprocess.run(ffmpeg_cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
                if os.path.exists(TEMP_VIDEO_PATH): os.remove(TEMP_VIDEO_PATH)
                print(f"\n✅ [系統大功告成] 最終有聲影片已存至：{OUTPUT_VIDEO_PATH}")
            except FileNotFoundError:
                print("\n❌ [錯誤] 找不到 FFmpeg！系統無法合併音軌。")
                print("👉 請確保您已下載 FFmpeg 並設定環境變數 (PATH)。")
                print(f"👉 您的無聲影片已保留在：{TEMP_VIDEO_PATH}")
            except subprocess.CalledProcessError as e:
                print(f"\n❌ [錯誤] FFmpeg 合併失敗。")
                print(f"👉 您的無聲影片已保留在：{TEMP_VIDEO_PATH}")
        else:
            print("❌ [錯誤] 找不到暫存的無聲影片，無法合併音軌.")
            
if __name__ == "__main__":
    main()