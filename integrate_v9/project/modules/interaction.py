import os
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import math
from collections import deque
from ultralytics import YOLO
from typing import Optional, List, Dict, Tuple, Any

class LegacyHandLms:
    def __init__(self, lms: Any):
        self.landmark = lms

class InteractionEngine:
    WRIST = 0
    THB_TIP = 4   # 🌟 新增：大拇指指尖（收攏檢查用）
    IDX_MCP = 5
    IDX_PIP = 6
    IDX_TIP = 8
    MID_MCP = 9
    MID_PIP = 10
    MID_TIP = 12
    RNG_MCP = 13
    RNG_PIP = 14
    RNG_TIP = 16
    PNK_MCP = 17
    PNK_PIP = 18
    PNK_TIP = 20

    def __init__(
        self,
        pose_model_path: Optional[str] = None,
        hand_model_path: Optional[str] = None,  # 🌟 新增：明確傳入 hand_landmarker.task 路徑，避免 __file__ 解析錯誤
        sma_window: int = 5,
        dwell_frames: int = 3,
        divider_ratio: float = 0.35,
        hold_frames: int = 12
    ):
        self.DWELL_FRAMES: int = dwell_frames
        self.divider_ratio: float = divider_ratio
        self.HOLD_FRAMES: int = hold_frames
        # 🌟 新增（P0-2）：Stage 8 指向額外約束
        # Stage 8（手機怪聲）沒有目標物，任何手部動作都可能誤觸。
        # 要求連續幀數 >= S8_MIN_DWELL_FRAMES（約 0.33 秒@30fps）
        # 且射線方向各幀偏差 < S8_DIR_STABLE_DEG，才視為有效指向。
        self.S8_MIN_DWELL_FRAMES: int = 10    # 連續 10 幀（≈0.33s）
        self.S8_DIR_STABLE_DEG: float = 25.0  # 方向偏差需 < 25°

        # ============================================================
        # 🌟 新增（P1-3）：全關卡指向命中的方向穩定性門檻
        #
        # 背景：P0-2 只把 _is_ray_dir_stable() 接到 Stage 8 的
        # last_child_pointing_stable 上，其餘所有關卡的命中判定
        # （analyze_interaction 的回傳值 child_hit_target）仍然只看
        # 「dwell >= DWELL_FRAMES 且射線碰到 YOLO 框」，沒有任何
        # 方向穩定性要求。
        #
        # 後果：小朋友揮手／手臂橫掃時，is_valid_pointing 每幀都判定
        # 「食指伸出、其餘彎曲」→ dwell 持續累加。但 dwell 證明的只是
        # 「手勢維持住了」，完全沒有證明「手臂有穩定瞄準某處」。
        # Pass 2 取 _robust_average_vector()，它會留下中位數附近的那一
        # 群向量再平均，所以掃動時仍然會生出一個看似合理、實際上由
        # 「剛好聚在一起的那幾幀」決定的方向——它掃過哪個框就報哪個框。
        #
        # 修正：命中判定改為與 Stage 8 同一把尺——要求**所有**歷史幀
        # 與均值的夾角都 < 門檻，也就是這個指向動作真的有停住。
        # （_robust_average_vector 是「挑出主群」，_is_ray_dir_stable
        #   是「確認沒有別群」，兩者互補，不是同一件事。）
        # 門檻與 S8_DIR_STABLE_DEG 同值但獨立，兩者可分開調整
        # （Stage 8 另外要求 dwell >= 10，族群不同）。
        # ============================================================
        self.POINTING_DIR_STABLE_DEG: float = 25.0  # 全關卡命中判定的方向偏差上限

        # ============================================================
        # 🌟 新增（P3-1）：「接觸或抓取不算指向」＋「瞄準要準」
        #
        # 背景：ray_intersects_box 的實際語意是
        #   「瞄準誤差 <= 目標框相對手腕的角半徑」，
        # 而角半徑由**手離物品多近**決定，不是由指向精度決定。
        # 實測（49／52／87 三支，見下表）：
        #
        #   手到框心 726px → 角半徑 11°  → 要求瞄準 <=11°（真指向 17° 被漏掉）
        #   手到框心 197px → 角半徑 62°  → 瞄準 57° 也算命中（誤報）
        #   手到框心  91px → 角半徑 148° → 瞄準 142° 也算命中（誤報）
        #
        # 也就是手越靠近物品，判定越寬鬆；手貼在物品上時角半徑逼近
        # 180°，任何方向都算命中。更嚴重的是：射線起點若落在框內，
        # Ray-AABB 的 tmin < 0 會被 max(0, tmin) 夾成 0，tmax >= 0 恆
        # 成立——**方向完全不參與運算**，手放在物品上必然回報命中。
        #
        # 這與「有接觸或抓取東西就不判斷指向」的判定原則正好相反。
        #
        # 修正：在 Ray-AABB 之外，另外加兩道與距離無關的條件——
        #   1. 接觸否決：指尖或手腕落在框內、或指尖離框太近 → 不算
        #   2. 瞄準閘  ：射線與「起點→框心」的夾角須 <= 門檻
        # 兩道都是**額外限制**，只會移除命中、不會新增命中，
        # 因此不可能製造出原本沒有的誤報。
        # ============================================================
        self.POINTING_AIM_MAX_DEG: float = 25.0
        # 指尖到目標框的最短距離，至少要有幾倍「手掌尺度」（手腕→中指掌指關節）。
        # 低於此值視為手已經碰到／抓著物品，不是在指它。
        self.POINTING_MIN_GAP_SCALE: float = 0.25

        # ============================================================
        # 🌟 新增（P5-1）：雙手靠在一起時不判定指向
        #
        # 判定原則新增條款：兩隻手靠在一起就不算指向。涵蓋兩種情境：
        #   (a) 小朋友自己雙手交握／互相把玩手指
        #   (b) 施測者的手伸到小朋友的手附近
        #
        # 為什麼需要這道：MediaPipe 遇到兩隻貼在一起的手時，會把它們
        # 擬合成**單一**骨架，產生幾何上完美的假指向——食指比中指突出
        # 0.6~1.0 掌長、PIP 彎角 1.3°、瞄準誤差 3.6°，所有手勢閘門
        # 全數通過。已在 87、90 兩支影片、六個片段確認同一模式。
        #
        # 為什麼不能用 MediaPipe 自己判：交握時它只回傳一隻手，
        # 「兩手靠近」這件事在 hand landmark 層面看不到。必須改用
        # YOLO-Pose 的手腕關鍵點（每個人各有左右腕）。
        #
        # 門檻取 0.8（單位：兒童肩寬）的實測依據：
        #   交握片段     0.46 ~ 0.48
        #   施測者手誤判 0.28 ~ 0.69
        #   確認的真指向 1.23（p10 0.53）
        #   摸鼻子/摸嘴巴 1.16 ~ 2.11（手確實分開，不該被擋）
        # 模擬計次：87-S6 誤報 2 次 -> 0 次；42-S4 真指向 1 次 -> 1 次。
        #
        # ⚠️ 門檻不可取 0.5~0.6：實測會讓 87-S6 的計次反而從 2 升到 4。
        # 部分否決會在命中訊號中切出空檔，空檔超過 POINTING_GAP_SEC
        # 就把一次連續誤報裂解成多次。要嘛擋乾淨、要嘛不要擋。
        #
        # 量不到手腕關鍵點時一律放行（fail-open）——無法量測不等於
        # 雙手靠近，擋下去只會製造漏偵。代價是姿勢不清楚的片段擋不到
        # （實測 90 號影片的三段交握，手腕信心全部低於 0.4）。
        # ============================================================
        self.POINTING_HANDS_APART_MIN: float = 0.8
        # 本幀兒童的手是否與另一隻手（自己的另一手或施測者的手）靠太近
        self.last_hands_too_close: bool = False

        # ============================================================
        # 🌟 新增（P6-6）：雙手靠近改以 MediaPipe 手部 21 點為主、骨架手腕為備援
        # 骨架（YOLO-Pose）手腕在雙手交疊時會亂跳：102-S4 小朋友雙手分開後
        # 立刻指出去，骨架比值卻逐幀在 0.08~0.85 之間跳，把真指向擋掉；
        # 103-S8 雙手確實靠在一起，比值卻剛好在 0.8 門檻上下一閃一閃，
        # 空檔讓誤報溜過。MediaPipe 量到的「兒童手 → 其他手最近指距」很平順
        # （103-S8 全程 0.13~0.43 掌長；102-S4 由 0.05 平順分開到 0.67）。
        # 判定：本幀 MediaPipe 量得到（兒童的手 + 至少另一隻手）就以指距為準，
        #       指距 < POINTING_HANDS_MP_GAP_MIN 掌長視為靠近；量不到
        #       （兩手重疊常被當成一隻手）才退回骨架手腕（P5-1）。
        # 2026-12-17 開發組 75 項重播（乾淨畫面）：
        #   骨架版：真指向 2/15、誤報 1（103-S8）
        #   骨架＋維持 3 幀（原 P6-4，已移除）：1/15、誤報 0（擋掉 102-S4）
        #   骨架雙門檻 0.8/0.9、0.8/1.0：1/15、誤報 0
        #   MediaPipe 為主、門檻 0.4~1.0 掌長：一律 2/15、誤報 0 → 取中間 0.6
        #   MediaPipe 量不到時直接放行（不退回骨架）：誤報 3 格（87-S6 等）
        # ============================================================
        self.POINTING_HANDS_MP_GAP_MIN: float = 0.6

        # ============================================================
        # 🌟 新增（P6-7）：兒童的手改由「裁兒童手臂區域、放大後」另外偵測
        # 整張 1920x1080 畫面上兒童的手只有幾十像素，MediaPipe 多半只抓到
        # 施測者的手：Stage 3/4 真指向格，兒童手送進手勢判定的幀數
        # 102-S3 只有 4 幀、93-S4 18 幀。裁出兒童肩/肘/腕外擴一個肩寬、
        # 放大 2 倍後再偵測，93-S3 取樣 26 幀中偵測到兒童手 5 -> 22 幀。
        # 做法（取代，不是合併）：
        #   - 整張畫面的偵測照舊跑（VIDEO 模式），但歸給兒童的手不再送判定，
        #     只用於 P6-6 雙手距離；兒童的手一律來自裁切偵測（IMAGE 模式，
        #     裁切框每幀變動，不適合 VIDEO 追蹤）。
        #   - 裁切偵測到的手，手腕要在兒童骨架手腕 CHILD_CROP_WRIST_MAX 肩寬內
        #     才認定是兒童的手（避免施測者伸進來的手被當成兒童的）。
        # 2026-12-18 開發組 75 項重播（P6-6 為基準）：
        #   取代：真指向 2/15 -> 4/15（+93-S3、51-S8），誤報 0
        #   只在原本偵測不到時才用裁切：3/15（漏 51-S8），誤報 0
        #   兩邊都用：4/15、誤報 0，但通過手勢判定的手多一倍（風險較高）
        #   放大 4 倍與 2 倍結果相同，取 2 倍（較省運算）
        # 剩下抓不到的格子主要是手勢判定擋下（往遠方/鏡頭指時食指被壓短、
        # 手太小關鍵點不準），不是偵測問題。
        # ============================================================
        self.CHILD_HAND_CROP: bool = True
        self.CHILD_CROP_SCALE: int = 2
        self.CHILD_CROP_KPT_CONF: float = 0.3
        self.CHILD_CROP_MIN_SHOULDER: float = 60.0
        self.CHILD_CROP_WRIST_MAX: float = 0.7
        # 本幀兒童食指尖座標與手掌尺度，供 resolve_child_pointing_hit 做接觸判定。
        # 每幀由 analyze_interaction 更新；沒有有效手勢時為 None。
        self.last_pointing_tip: Dict[str, Optional[Tuple[int, int]]] = {"Child": None, "Tester": None}
        self.last_pointing_scale: Dict[str, float] = {"Child": 0.0, "Tester": 0.0}

        # ============================================================
        # 🌟 新增（B2）：跳幀補償
        # dwell_counters 是「analyze_interaction 被呼叫幾次」，不是影片幀數。
        # 主迴圈只在 frame_count % YOLO_SKIP == 0 時呼叫本函式，所以
        # DWELL_FRAMES=3 實際代表 3 × YOLO_SKIP 幀、S8_MIN_DWELL_FRAMES=10
        # 實際代表 10 × YOLO_SKIP 幀（註解寫的「≈0.33s@30fps」只在
        # YOLO_SKIP=1 時成立）。UI 允許使用者自由調整跳幀，一旦調成 2，
        # 同一支影片就會跑出不同結果。
        # 呼叫端請用 set_frame_stride() 告知目前的 YOLO_SKIP，
        # 門檻會自動換算回「真實幀數」語意。預設 1，行為與原本完全相同。
        # ============================================================
        self.frame_stride: int = 1

        print(">>> [InteractionEngine] 載入人類骨架模型 (YOLO-Pose)...")
        if pose_model_path and os.path.exists(pose_model_path):
            self.model_human = YOLO(pose_model_path)
        else:
            self.model_human = YOLO('yolo11n-pose.pt')

        print(">>> [InteractionEngine] 載入 MediaPipe Hand Landmarker (Tasks API VIDEO MODE)...")
        # 🌟 修改：優先使用明確傳入的 hand_model_path；
        #          退回 __file__ 推算（Windows junction/symlink 下可能解析錯誤）
        if hand_model_path and os.path.exists(hand_model_path):
            model_path = hand_model_path
        else:
            # 🌟 修改：hand_landmarker.task 實際放在 model/gaze/ 子目錄下
            model_path = os.path.join(
                os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                'model', 'gaze', 'hand_landmarker.task'
            )
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"❌ 找不到 MediaPipe 模型檔案: {model_path}")

        base_options = python.BaseOptions(model_asset_path=model_path)
        options = vision.HandLandmarkerOptions(
            base_options=base_options,
            # 🌟 修改 1：num_hands 4 -> 2
            # 場景中最多 2 人，每人最多 1 隻手即可。
            # 原本 4 隻讓 MediaPipe 拼命去找第 3、4 隻手，
            # 導致把臉、衣服紋路都誤判為手。
            num_hands=2,
            running_mode=vision.RunningMode.VIDEO,
            # 🌟 修改 4：信心閾值回調（0.50 → 0.40）
            # 0.50 實測會漏掉清楚伸手指物的真手（整隻手完全沒被偵測）。
            # 「被遮擋不形成射線」的把關改由影像實體驗證負責
            # （食指連線皮膚比例＋關節皮膚檢查——幻覺/被遮擋的手
            # 在那裡的分數趨近 0，照樣被擋），源頭偵測回到合理水準。
            min_hand_detection_confidence=0.40,
            min_hand_presence_confidence=0.40,
            min_tracking_confidence=0.35
        )
        self.mp_hands = vision.HandLandmarker.create_from_options(options)
        # 🌟 新增（P6-7）：兒童裁切區專用偵測器。裁切框每幀變動，用 IMAGE 模式逐張偵測。
        self.mp_hands_crop = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
            base_options=python.BaseOptions(model_asset_path=model_path),
            num_hands=2,
            running_mode=vision.RunningMode.IMAGE,
            min_hand_detection_confidence=0.40,
            min_hand_presence_confidence=0.40,
        ))
        self.timestamp_ms: int = 0
        # 🌟 新增：本幀「小朋友指向射線是否存在」（不看有沒有指中物品）
        # Stage 8（怪聲）的指向計分只需要射線存在即可，由 main 讀取此屬性
        self.last_child_pointing_active: bool = False
        # 🌟 新增（P0-2）：Stage 8 嚴格版指向旗標
        # 同時滿足：連續幀 >= S8_MIN_DWELL_FRAMES 且方向偏差 < S8_DIR_STABLE_DEG
        # main.py / hurry/main.py 在 Stage 8 應改用此屬性
        self.last_child_pointing_stable: bool = False
        self._ts_base: int = 0  # 🌟 新增：批次模式跨影片 elapsed_ms 基準偏移

        self.C_CHILD: Tuple[int, int, int] = (0, 255, 0)
        self.C_TESTER: Tuple[int, int, int] = (0, 165, 255)

        self.dwell_counters: Dict[str, int] = {"Child": 0, "Tester": 0}
        self.hold_counters: Dict[str, int] = {"Child": 0, "Tester": 0}

        self.ray_history: Dict[str, Dict[str, deque]] = {
            "Child": {"origin": deque(maxlen=sma_window), "vector": deque(maxlen=sma_window)},
            "Tester": {"origin": deque(maxlen=sma_window), "vector": deque(maxlen=sma_window)}
        }
        self.track_owner_votes: Dict[int, deque] = {}
        self.owner_vote_window: int = max(5, sma_window * 2)
        # 🌟 清理：移除 ray_angle_history——只有初始化與清空、從未寫入或讀取的死狀態

        # ============================================================
        # 🌟 新增（問題1：邊界處歸屬閃爍）：手部歸屬追蹤器
        # 以「手腕位置」跨幀匹配同一隻手，對逐幀的 raw owner 做多數投票，
        # 並加入遲滯：必須連續多幀壓倒性的相反證據才允許換主人，
        # 避免手在 Tester/Child 分界線附近時綠橘來回跳。
        # 每個 track: {"pos": (x,y), "owner": str, "votes": deque, "age": int}
        # ============================================================
        self.hand_owner_tracks: List[Dict[str, Any]] = []
        self.HAND_TRACK_DIST_RATIO: float = 0.10   # 匹配半徑（佔幀寬比例）
        self.HAND_OWNER_VOTE_WIN: int = 11         # 投票視窗（幀）
        self.HAND_OWNER_SWITCH_RATIO: float = 0.7  # 相反票數佔比 ≥ 0.7 才換主人
        self.HAND_TRACK_MAX_AGE: int = 15          # 連續幾幀沒匹配到就刪除 track

        # ============================================================
        # 🌟 新增（A1）：施測者頭部框
        # TH（看回施測者）原本用「畫面左 35% 的滿版長條」當判定框。
        # 兒童眼睛在右側，只要視線 x 分量為負就必定與該框相交——
        # 框測試在數學上恆真，真正生效的只有 pitch/yaw 兩個角度門檻。
        # 這裡輸出施測者真實的頭部框，讓主迴圈拿去做 TH 判定。
        # 每幀更新；取不到時（施測者未偵測到、或頭部關鍵點信心不足）為 None，
        # 由呼叫端決定退路。
        # ============================================================
        self.last_tester_head_box: Optional[Tuple[float, float, float, float]] = None
        # 頭部關鍵點（鼻/眼/耳）採用的最低信心度
        self.HEAD_KPT_CONF_TH: float = 0.30
        # 由肩寬推估頭部半徑的係數。頭寬約 0.6 倍肩寬 → 半寬約 0.3；
        # 取 0.40 讓框涵蓋頭髮與下巴，避免只框住五官。
        self.HEAD_SIZE_FROM_SHOULDER: float = 0.40

        # ============================================================
        # 🌟 新增（B1）：前臂與手指的共線性門檻（度）
        # 真正的指向：前臂朝目標伸出，手肘→手腕→食指尖大致共線。
        # 而「抓著袋子／壓在桌面／操作平板」的手，前臂朝下、
        # MediaPipe 偵測到的「食指」卻朝側面，兩者夾角很大。
        # 這正是 2026-09-13 調閱輸出影片後確認的剩餘假陽性類型
        # （49-S7 抓束口袋、90-S8 壓桌面、90-S9 操作平板）。
        #
        # 既有的 align 檢查（is_valid_pointing 內）只比對手掌內部
        # （手腕→食指根 vs 食指根→指尖），完全沒有用到手臂資訊。
        #
        # ⚠️ 2026-09-14 實測：75° 太寬鬆，對結果完全沒有影響
        # （Pointing 的 TP/FP/FN 一格未變，輸出影片上也找不到
        #  `x arm-align` 標記）。90 號 176.9s 的右手壓在布上，
        # 前臂與「食指」都朝左下、夾角本來就小，75° 擋不住。
        # 調整為 45°。真正的指向通常在 0~40° 之間；手在操作物體時
        # 前臂朝下、食指朝側，多半會超過。
        # 驗收方式：輸出影片上應該開始出現 `x arm-align`；
        # 若仍完全沒有，代表 _forearm_vector 回傳 None
        #（手肘/手腕信心低於 ARM_KPT_CONF_TH），要改的是那裡而不是角度。
        # 真陽性紅線：42-S4、49-S7、52-S7 這三個必須存活。
        # 設為 None 可完全停用此檢查。
        # ============================================================
        self.ARM_FINGER_MAX_ANGLE: Optional[float] = 45.0
        # 手肘／手腕關鍵點採用的最低信心度
        self.ARM_KPT_CONF_TH: float = 0.35

    def set_frame_stride(self, stride: int) -> None:
        """🌟 新增（B2）：告知本引擎「每幾幀才被呼叫一次」（= YOLO_SKIP）。

        dwell / hold 這類以呼叫次數累加的門檻會據此換算，
        讓 DWELL_FRAMES、S8_MIN_DWELL_FRAMES、HOLD_FRAMES 維持
        「真實影片幀數」的語意，不隨跳幀設定漂移。
        """
        self.frame_stride = max(1, int(stride))

    def _stride_frames(self, n_frames: int) -> int:
        """把「真實幀數」門檻換算成「呼叫次數」門檻（至少 1 次）。"""
        if self.frame_stride <= 1:
            return n_frames
        return max(1, int(round(n_frames / float(self.frame_stride))))

    def _forearm_vector(self, person: dict, wrist_px: Tuple[int, int]
                        ) -> Optional[np.ndarray]:
        """🌟 新增（B1）：回傳該人「手肘→手腕」的前臂向量。

        左右兩側都算，取 YOLO 手腕與 MediaPipe 手腕較接近的那一側
        （不信任 MediaPipe 的 handedness——第三人稱鏡頭下常被標反，
        這與 calculate_arm_link_score 的處理原則一致）。
        關鍵點信心不足時回傳 None，呼叫端應視為「無法驗證」而不阻擋。
        """
        kpts, confs = person["kpts"], person["confs"]
        best_vec, best_d = None, float("inf")
        for e_idx, w_idx in ((7, 9), (8, 10)):   # (左肘,左腕) / (右肘,右腕)
            if confs[e_idx] <= self.ARM_KPT_CONF_TH or confs[w_idx] <= self.ARM_KPT_CONF_TH:
                continue
            wx, wy = float(kpts[w_idx][0]), float(kpts[w_idx][1])
            d = math.hypot(float(wrist_px[0]) - wx, float(wrist_px[1]) - wy)
            if d < best_d:
                best_d = d
                best_vec = np.array([wx - float(kpts[e_idx][0]),
                                     wy - float(kpts[e_idx][1])], dtype=float)
        if best_vec is None or np.linalg.norm(best_vec) < 1e-6:
            return None
        return best_vec

    def _compute_head_box(self, yolo_people: List[dict], owner: str
                          ) -> Optional[Tuple[float, float, float, float]]:
        """🌟 新增（A1）：用 YOLO-Pose 的鼻/眼/耳關鍵點推出指定角色的頭部框。

        半徑取「關鍵點實際散布」與「由肩寬推估的頭部尺寸」的較大者——
        側臉時只看得到單側耳朵與眼睛，散布會嚴重低估，需要肩寬當地板值。
        回傳 (x1, y1, x2, y2)；無法取得時回傳 None。
        """
        for person in yolo_people:
            if person["owner"] != owner:
                continue
            kpts, confs = person["kpts"], person["confs"]
            pts = [kpts[i] for i in self.FACE_KPT_INDICES
                   if confs[i] > self.HEAD_KPT_CONF_TH]
            if not pts:
                return None
            xs = [float(p[0]) for p in pts]
            ys = [float(p[1]) for p in pts]
            cx, cy = sum(xs) / len(xs), sum(ys) / len(ys)
            spread = max(max(xs) - min(xs), max(ys) - min(ys)) / 2.0
            scale_based = float(person.get("scale", 0.0)) * self.HEAD_SIZE_FROM_SHOULDER
            r = max(spread, scale_based, 1.0)
            return (cx - r, cy - r, cx + r, cy + r)
        return None

    @staticmethod
    def get_angle(v1: np.ndarray, v2: np.ndarray) -> float:
        unit_v1 = v1 / (np.linalg.norm(v1) + 1e-9)
        unit_v2 = v2 / (np.linalg.norm(v2) + 1e-9)
        dot_product = np.clip(np.dot(unit_v1, unit_v2), -1.0, 1.0)
        return float(np.degrees(np.arccos(dot_product)))

    @staticmethod
    def _hand_scale(wri: np.ndarray, mid_mcp: np.ndarray) -> float:
        scale = float(np.linalg.norm(mid_mcp - wri))
        return max(scale, 1e-6)

    @staticmethod
    def draw_25d_laser(frame: np.ndarray, start_pt: Tuple[int, int], end_pt: Tuple[int, int], color: Tuple[int, int, int]) -> None:
        overlay = frame.copy()
        cv2.line(overlay, start_pt, end_pt, color, 16, lineType=cv2.LINE_AA)
        cv2.line(overlay, start_pt, end_pt, (255, 255, 255), 6, lineType=cv2.LINE_AA)
        alpha = 0.5
        cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)
        cv2.line(frame, start_pt, end_pt, (255, 255, 255), 2, lineType=cv2.LINE_AA)
        cv2.circle(frame, start_pt, 6, (255, 255, 255), -1)
        cv2.circle(frame, start_pt, 9, color, 2)

    # 🌟 新增：指向除錯顯示——射線沒形成時，在手旁邊顯示是哪一關擋掉的
    # （調校完成、確認判定穩定後可改為 False 關閉顯示）
    POINTING_DEBUG = True

    def is_valid_pointing(self, landmarks: LegacyHandLms, frame_w: int, frame_h: int, owner: str,
                          frame: Optional[np.ndarray] = None,
                          arm_vec: Optional[np.ndarray] = None,
                          world: Optional[np.ndarray] = None) -> Optional[float]:
        # world：MediaPipe hand_world_landmarks（21×3，公尺，以手為原點）。
        # 單一相機下由模型推估的手部 3D 形狀，只用於手內部角度（P6-3），
        # 不代表手與物品之間的真實距離。None 時一律走 2D。
        # 🌟 新增：記錄拒絕原因（供除錯顯示），成功時為 None
        self.last_reject_reason: Optional[str] = None

        def rej(code: str):
            self.last_reject_reason = code
            return None

        def get_pt(idx: int) -> np.ndarray:
            return np.array([landmarks.landmark[idx].x * frame_w, landmarks.landmark[idx].y * frame_h])

        wri = get_pt(self.WRIST)
        idx_mcp = get_pt(self.IDX_MCP)
        idx_pip = get_pt(self.IDX_PIP)
        idx_tip = get_pt(self.IDX_TIP)
        mid_mcp = get_pt(self.MID_MCP)
        mid_pip = get_pt(self.MID_PIP)
        mid_tip = get_pt(self.MID_TIP)
        rng_mcp = get_pt(self.RNG_MCP)
        rng_pip = get_pt(self.RNG_PIP)
        rng_tip = get_pt(self.RNG_TIP)
        pnk_mcp = get_pt(self.PNK_MCP)
        pnk_pip = get_pt(self.PNK_PIP)
        pnk_tip = get_pt(self.PNK_TIP)

        margin = 0.01
        for node in [self.WRIST, self.IDX_MCP, self.IDX_PIP, self.IDX_TIP, self.MID_PIP, self.MID_TIP, self.RNG_PIP, self.RNG_TIP]:
            lm = landmarks.landmark[node]
            if not (margin <= lm.x <= 1-margin and margin <= lm.y <= 1-margin):
                return rej("edge")       # 關鍵點貼近畫面邊緣

        dist = lambda p1, p2: float(np.linalg.norm(p1 - p2))
        scale = self._hand_scale(wri, mid_mcp)

        if dist(idx_tip, idx_mcp) <= dist(idx_pip, idx_mcp) + 0.04 * scale: return rej("idx-curl")   # 食指未伸直
        if dist(idx_tip, wri) < 0.17 * scale: return rej("idx-short")                                # 食指過短/被遮

        # ============================================================
        # 🌟 新增（問題4：射線連錯手指）：食指尖必須是「離手腕最遠」的指尖
        # 若中指/無名指/小指尖比食指尖更遠，代表：
        #   (a) 這不是標準指向手勢（伸出的是別根手指），或
        #   (b) MediaPipe landmark 標錯位（"食指" landmark 實際落在中指上）
        # 兩種情況都不該形成射線，直接拒絕，保證射線永遠是手腕→食指。
        # ============================================================
        d_idx_wri = dist(idx_tip, wri)
        if d_idx_wri <= dist(mid_tip, wri): return rej("not-far(mid)")
        if d_idx_wri <= dist(rng_tip, wri): return rej("not-far(rng)")
        if d_idx_wri <= dist(pnk_tip, wri): return rej("not-far(pnk)")

        # ============================================================
        # 🌟 新增（問題3：手放桌上誤生成射線）：兩種角色一律要求
        # 中指與無名指「彎曲」。手平放桌面時五指全部伸直，
        # 中指/無名指尖會遠超過其 PIP，此檢查會直接拒絕。
        # 真正的指向手勢（食指伸、其餘捲起）不受影響。
        # ============================================================
        # 🌟 修改：彎曲判定門檻 0.10 → 0.30 倍掌長（「必須全彎」放寬為「不能完全伸直」）
        # 小朋友指物時中指/無名指常只是半開（指尖超過 PIP 約 0.2~0.3 倍掌長），
        # 0.10 會把這種真指向誤判成手掌平放。完全伸直時指尖超過 PIP 約 0.5 倍
        # 掌長，0.30 仍擋得住；且手平放的情況在前面「食指明顯比中指長」與
        # 「食指是最遠指尖」兩道優勢檢查就會先被拒絕，防護不依賴這一關。
        is_mid_folded = dist(mid_tip, wri) < dist(mid_pip, wri) + 0.30 * scale
        is_rng_folded = dist(rng_tip, wri) < dist(rng_pip, wri) + 0.30 * scale
        if not (is_mid_folded and is_rng_folded): return rej("mid/rng")  # 中指/無名指完全伸直

        # ============================================================
        # 🌟 新增：標準指向手勢的完整四指檢查
        # 有效指向 = 只有食指伸出、「其他四指全部縮起」：
        # 1. 小指也必須彎曲（原本只檢查中指與無名指）
        # 2. 大拇指必須收攏貼著拳頭——拇指尖需靠近食指或中指的
        #    掌指關節（距離 <= 0.6 倍手掌長）。比出「讚」或 L 形
        #    手勢時拇指外張，距離會遠超此值 → 不形成射線。
        # ============================================================
        # 🌟 修改：同中指/無名指，小指彎曲門檻 0.10 → 0.30 倍掌長
        is_pnk_folded = dist(pnk_tip, wri) < dist(pnk_pip, wri) + 0.30 * scale
        if not is_pnk_folded: return rej("pinky")  # 小指完全伸直

        thb_tip = get_pt(self.THB_TIP)
        # 🌟 修改：0.60 → 0.80。小朋友指物時拇指常半張開（不像大人收攏），
        # 0.60 會誤殺真指向；比「讚」/L 形手勢的拇指距離（~1.0 倍掌長）仍會被擋。
        if min(dist(thb_tip, idx_mcp), dist(thb_tip, mid_mcp)) > 0.80 * scale:
            return rej("thumb")  # 拇指外張：非標準指向手勢

        if owner == "Tester":
            dist_idx = dist(idx_tip, idx_mcp)
            if dist_idx <= dist(mid_tip, mid_mcp) or dist_idx <= dist(rng_tip, rng_mcp) or dist_idx <= dist(pnk_tip, pnk_mcp):
                return rej("t-idx<other")
            if dist(idx_tip, wri) < dist(mid_tip, wri) + 0.13 * scale: return rej("t-idx~mid")
            if (idx_tip[0] - wri[0]) < 0.07 * scale: return rej("t-dir")
            # 🌟 新增（問題3）：食指方向須與手腕→食指根方向大致一致（同兒童標準、稍寬鬆）
            if self.get_angle(idx_mcp - wri, idx_tip - idx_mcp) > 55: return rej("t-align")
        else:
            if dist(idx_tip, wri) <= dist(mid_tip, wri) + 0.07 * scale: return rej("idx~mid")
            # 🌟 修改：40 → 55。手貼桌、手腕在後下方時，手腕→食指根與
            # 食指根→指尖的夾角天然偏大，40° 會誤殺這種常見的桌面指物姿勢。
            # 🌟 修改（P6-3）：有 3D world landmarks 時改用 3D 夾角，門檻不變。
            if self._child_align_deg(wri, idx_mcp, idx_tip, world) > 55: return rej("align")

        idx_angle = self.get_angle(idx_pip - idx_mcp, idx_tip - idx_pip)
        # 🌟 新增（問題3）：食指本身必須打直（PIP 彎曲角 ≤ 45°）。
        # 手鬆放桌上、食指微彎垂下時角度會超標，不形成射線。
        if idx_angle > 45: return rej("pip-bend")

        # ============================================================
        # 🌟 新增（B1）：前臂與手指的共線性
        # 真正的指向是「整條手臂朝目標伸出」，手肘→手腕與手腕→食指尖
        # 大致同向；手在操作物體時前臂朝下、食指朝側面，夾角很大。
        # arm_vec 為 None（手肘/手腕關鍵點信心不足）時不阻擋——
        # 無法驗證不等於不合格，維持既有行為避免製造漏偵。
        # ============================================================
        if arm_vec is not None and self.ARM_FINGER_MAX_ANGLE is not None:
            if self.get_angle(arm_vec, idx_tip - wri) > self.ARM_FINGER_MAX_ANGLE:
                return rej("arm-align")

        # ============================================================
        # 🌟 新增：食指「實體驗證」（抓 MediaPipe 幻覺手指）
        # 鬆握拳、手被氣球等物體遮擋時，MediaPipe 會幻想出一根伸直的
        # 食指——關鍵點是錯的，上面所有幾何檢查都會通過。
        # 驗證方式：真手指的 PIP→TIP 連線像素必是皮膚色；
        # 幻覺手指的連線落在牆面/物體上，皮膚色比例趨近 0 → 拒絕。
        # ============================================================
        if frame is not None:
            if self._finger_pixels_skin_ratio(frame, idx_pip, idx_tip,
                                              self.FINGER_SKIN_SAMPLES) < self.FINGER_SKIN_MIN_RATIO:
                return rej("skin-finger")  # 食指連線非皮膚（幻覺/遮擋）

            # ============================================================
            # 🌟 新增：手背關節實體驗證（被遮擋就不形成射線）
            # 四個掌指關節（食/中/無名/小指根部）取樣皮膚色，
            # 至少 KNUCKLE_MIN_SKIN 個是皮膚才視為「手清楚可見」。
            # 手被氣球/物品遮擋時，關節位置取樣到的是遮擋物顏色
            # → 不夠確認 → 拒絕形成射線。
            # ============================================================
            knuckle_skin = sum(
                1 for kp in [idx_mcp, mid_mcp, rng_mcp, pnk_mcp]
                if self._point_is_skin(frame, kp[0], kp[1])
            )
            if knuckle_skin < self.KNUCKLE_MIN_SKIN:
                return rej("knuckle")  # 關節非皮膚（手被遮擋）

        return idx_angle

    def _child_align_deg(self, wri: np.ndarray, idx_mcp: np.ndarray, idx_tip: np.ndarray,
                         world: Optional[np.ndarray] = None) -> float:
        """🌟 新增（P6-3）：兒童 align 檢查的夾角（手腕→食指根 vs 食指根→指尖）。

        有 MediaPipe 3D world landmarks 時用 3D 計算，否則退回 2D 像素座標。

        為什麼：2D 畫面上手一側轉或斜放，這兩段的投影方向就會被透視壓歪，
        真正伸直的食指也可能量出 60°～90°。world landmarks 是模型從單張畫面
        推估的手部 3D 形狀，手內部的角度比 2D 投影準。
        2026-12-16 離線重播（使用者回看的 49 格 + 開發組 26 段人工標註）：
        門檻維持 55°、只換成 3D，誤報格 6 -> 1，真指向（42-S4）不變。
        """
        if world is not None:
            w = np.asarray(world, dtype=float)
            if w.ndim == 2 and w.shape[0] > self.IDX_TIP and w.shape[1] >= 3:
                v1 = w[self.IDX_MCP] - w[self.WRIST]
                v2 = w[self.IDX_TIP] - w[self.IDX_MCP]
                if np.linalg.norm(v1) > 1e-9 and np.linalg.norm(v2) > 1e-9:
                    return self.get_angle(v1, v2)
        return self.get_angle(idx_mcp - wri, idx_tip - idx_mcp)

    @staticmethod
    def calculate_arm_link_score(mp_wrist: Tuple[int, int], kpts: np.ndarray, confs: np.ndarray, side: str = "right", scale: float = 1.0) -> float:
        s_idx, e_idx, w_idx = (6, 8, 10) if side == "right" else (5, 7, 9)
        scale = max(float(scale), 1e-6)
        if confs[w_idx] > 0.4: return float(np.linalg.norm(np.array(mp_wrist) - np.array(kpts[w_idx]))) / scale
        if confs[e_idx] > 0.4 and confs[s_idx] > 0.4:
            S, E, W_mp = np.array(kpts[s_idx]), np.array(kpts[e_idx]), np.array(mp_wrist)
            arm_vec = E - S
            arm_len = np.linalg.norm(arm_vec)
            if arm_len == 0: return float('inf')
            unit_arm = arm_vec / arm_len
            elbow_to_mp = W_mp - E
            proj_len = np.dot(elbow_to_mp, unit_arm)
            if proj_len < -0.25 * scale: return float('inf')
            dist_to_line = np.abs(np.cross(unit_arm, elbow_to_mp))
            return float((dist_to_line + (proj_len * 0.1)) / scale)
        if confs[e_idx] > 0.4: return float(np.linalg.norm(np.array(mp_wrist) - np.array(kpts[e_idx])) / scale + 0.4)
        if confs[s_idx] > 0.4: return float(np.linalg.norm(np.array(mp_wrist) - np.array(kpts[s_idx])) / scale + 0.8)
        return float('inf')

    @staticmethod
    def estimate_body_scale(kpts: np.ndarray, confs: np.ndarray, box: np.ndarray) -> float:
        if confs[5] > 0.4 and confs[6] > 0.4:
            shoulder_width = float(np.linalg.norm(kpts[5] - kpts[6]))
            if shoulder_width > 1e-3:
                return shoulder_width
        box_w = float(box[2] - box[0])
        box_h = float(box[3] - box[1])
        return max(float(np.hypot(box_w, box_h)) * 0.3, 1.0)

    def _is_ray_dir_stable(self, owner: str, max_deg: float = 25.0) -> bool:
        """🌟 新增（P0-2）：檢查 ray_history 中各幀射線方向是否穩定。
        計算所有歷史向量與其均值向量的夾角，若最大偏差 < max_deg 回傳 True。
        歷史向量少於 2 筆時（剛開始指向）直接回傳 False，避免單幀誤判。
        """
        vecs = list(self.ray_history[owner]["vector"])
        if len(vecs) < 2:
            return False
        norms = [np.linalg.norm(v) for v in vecs]
        if any(n < 1e-6 for n in norms):
            return False
        units = [v / n for v, n in zip(vecs, norms)]
        mean_vec = np.mean(units, axis=0)
        mean_norm = np.linalg.norm(mean_vec)
        if mean_norm < 1e-6:
            return False
        mean_unit = mean_vec / mean_norm
        # 計算每個向量與均值的夾角（弧度 → 角度）
        for u in units:
            cos_a = float(np.clip(np.dot(u, mean_unit), -1.0, 1.0))
            angle_deg = math.degrees(math.acos(cos_a))
            if angle_deg > max_deg:
                return False
        return True

    @staticmethod
    def ray_intersects_box(
        origin: Tuple[float, float],
        dir_vec: np.ndarray,
        box: Tuple[float, float, float, float],
        max_t: Optional[float] = None,
        reject_origin_inside: bool = True,
    ) -> bool:
        """Ray-AABB 碰撞檢測。
        🌟 新增（P0-3）：max_t 參數限制射線有效長度（像素單位），
        防止「指向近處，射線在影像上穿過遠端物件框」的誤命中。
        呼叫端傳入 max_t = 0.6 × 畫面對角線。

        🌟 新增（P3-1）：reject_origin_inside——起點落在框內時直接回傳 False。
        原本起點在框內時 tmin < 0，被 max(0, tmin) 夾成 0，於是 tmax >= 0
        恆成立，**方向完全不參與運算**，回傳值永遠是 True。實測 52 號影片
        Stage 7 的 4 個命中幀全部是這種情形（食指實際指向物品的反方向，
        夾角 142°）。這種幾何代表「手放在／伸進物品上」，依判定原則屬於
        接觸而非指向，應當否決而不是必定命中。
        """
        ox, oy = origin; dx, dy = dir_vec; x1, y1, x2, y2 = box
        if reject_origin_inside and x1 <= ox <= x2 and y1 <= oy <= y2:
            return False
        dx = dx if dx != 0 else 1e-9; dy = dy if dy != 0 else 1e-9
        tx1, tx2 = (x1 - ox) / dx, (x2 - ox) / dx
        ty1, ty2 = (y1 - oy) / dy, (y2 - oy) / dy
        tmin = max(min(tx1, tx2), min(ty1, ty2)); tmax = min(max(tx1, tx2), max(ty1, ty2))
        # 🌟 新增（P0-3）：套用射線長度上限
        if max_t is not None:
            tmax = min(tmax, max_t)
        return bool(tmax >= max(0, tmin))

    def draw_dashed_rectangle(self, img: np.ndarray, pt1: Tuple[int, int], pt2: Tuple[int, int], color: Tuple[int, int, int], thickness: int = 1) -> None:
        x1, y1 = pt1; x2, y2 = pt2; length = 15
        lines = [((x1, y1), (x1+length, y1)), ((x1, y1), (x1, y1+length)),
                 ((x2, y1), (x2-length, y1)), ((x2, y1), (x2, y1+length)),
                 ((x1, y2), (x1+length, y2)), ((x1, y2), (x1, y2-length)),
                 ((x2, y2), (x2-length, y2)), ((x2, y2), (x2, y2-length))]
        for pt_a, pt_b in lines: cv2.line(img, pt_a, pt_b, color, thickness)

    # 🌟 新增：食指「實體驗證」參數
    # 沿食指 PIP→TIP 連線取樣的點數，與判定為真手指所需的皮膚色比例
    # 🌟 修改：0.7 → 0.55——0.7 會因動態模糊/光線讓真指向被誤殺；
    # 幻覺手指落在牆面/物體上的比例趨近 0，0.55 照樣擋得住。
    FINGER_SKIN_SAMPLES = 8
    FINGER_SKIN_MIN_RATIO = 0.55
    # 🌟 新增：手背關節實體驗證——四個掌指關節（食/中/無名/小指根部）
    # 中至少要有幾個取樣到皮膚色。手被氣球等物體遮擋時，
    # 關節位置取樣到的是遮擋物顏色 → 拒絕形成射線。
    # 🌟 修改：3 → 2——手側向鏡頭時部分關節有陰影；被遮擋的手 0~1 個仍被擋。
    KNUCKLE_MIN_SKIN = 2

    @staticmethod
    def _point_is_skin(frame: np.ndarray, px: float, py: float) -> bool:
        """🌟 新增：檢查座標附近 5×5 區域是否含皮膚色像素（>= 20%）。"""
        h, w = frame.shape[:2]
        x, y = int(px), int(py)
        if not (0 <= x < w and 0 <= y < h):
            return False
        patch = frame[max(0, y-2):y+3, max(0, x-2):x+3]
        if patch.size == 0:
            return False
        ycrcb = cv2.cvtColor(patch, cv2.COLOR_BGR2YCrCb)
        mask = cv2.inRange(ycrcb, (0, 133, 77), (255, 173, 127))
        return (np.count_nonzero(mask) / mask.size) >= 0.2

    @staticmethod
    def _finger_pixels_skin_ratio(frame: np.ndarray, p_start: np.ndarray, p_end: np.ndarray, samples: int = 8) -> float:
        """
        🌟 新增：食指實體驗證——檢查 PIP→TIP 連線上的像素是否為皮膚色。
        MediaPipe 在鬆握拳、手被物體遮擋時會「幻想」出一根伸直的食指，
        關鍵點幾何檢查全部會過，但幻覺手指的連線落在背景（牆面/物體）上。
        真手指 → 連線像素是皮膚色；幻覺 → 是背景色，直接識破。
        取樣範圍取 10%~70%（避開指尖端的視覺化圓點與 MCP 根部陰影）。
        """
        h, w = frame.shape[:2]
        ok, total = 0, 0
        for i in range(samples):
            t = 0.10 + 0.60 * (i + 0.5) / samples
            x = int(p_start[0] + (p_end[0] - p_start[0]) * t)
            y = int(p_start[1] + (p_end[1] - p_start[1]) * t)
            if not (0 <= x < w and 0 <= y < h):
                continue
            patch = frame[max(0, y-2):y+3, max(0, x-2):x+3]
            if patch.size == 0:
                continue
            ycrcb = cv2.cvtColor(patch, cv2.COLOR_BGR2YCrCb)
            mask = cv2.inRange(ycrcb, (0, 133, 77), (255, 173, 127))
            total += 1
            if np.count_nonzero(mask) / mask.size >= 0.2:
                ok += 1
        if total == 0:
            return 1.0  # 完全無法取樣（畫面邊緣）：不擋，交由其他檢查
        return ok / total

    @staticmethod
    def _robust_average_vector(vectors: List[np.ndarray], max_deviation_deg: float = 25.0) -> np.ndarray:
        if len(vectors) == 1:
            return vectors[0]
        angles_x = []
        for v in vectors:
            norm = np.linalg.norm(v)
            if norm > 1e-6:
                angles_x.append(math.degrees(math.atan2(v[1], v[0])))
        if not angles_x:
            return np.mean(vectors, axis=0)
        median_angle = float(np.median(angles_x))
        kept = []
        for v in vectors:
            norm = np.linalg.norm(v)
            if norm <= 1e-6:
                continue
            ang = math.degrees(math.atan2(v[1], v[0]))
            diff = abs(((ang - median_angle) + 180) % 360 - 180)
            if diff <= max_deviation_deg:
                kept.append(v)
        if not kept:
            kept = vectors
        return np.mean(kept, axis=0)

    # ============================================================
    # 🌟 新增：臉部關鍵點排斥半徑（像素）
    # COCO 關鍵點 0=鼻子, 1=左眼, 2=右眼, 3=左耳, 4=右耳
    # MediaPipe 偵測到的「手腕」若落在此半徑內，視為臉部誤判，跳過。
    # ============================================================
    FACE_KPT_INDICES = [0, 1, 2, 3, 4]
    FACE_REJECT_RADIUS = 90  # 像素（地板值；近距離/高解析度時改用 body_scale 放大）
    # 🌟 新增：臉部排斥半徑的 body_scale 係數
    # body_scale ≈ 肩寬；臉部關鍵點大致落在 ~0.6 倍肩寬內，故以此正規化排斥半徑，
    # 避免固定 90px 在近距離/高解析度下太小、或誤殺靠近自己臉部的真實指向手。
    # 🌟 修改：0.6 → 0.45。小朋友把手橫過自己臉前指物時，手腕會落進
    # 0.6 倍肩寬的排斥圈被整隻跳過（畫面上完全沒有手部標記）。
    # 真正的「臉被誤判成手」其手腕都落在臉框內（< ~0.4 倍肩寬），0.45 仍擋得住。
    FACE_REJECT_SCALE_K = 0.45

    # 🌟 修改：手部幾何驗證常數
    # 手腕到任意手指關鍵點最大距離（佔幀寬比例）
    # 原本 0.25（480px@1920）太嚴：近距離手腕到中指尖距離可達 500-600px → 合法手被拒
    # 改為 0.55（1056px@1920）：跨人汙染 span > 65% 仍被 YOLO 跨區可見性檢查攔截
    MAX_HAND_SPAN_RATIO = 0.55
    # 食指尖到手腕最小距離（佔幀寬比例）
    # 低於此距離代表手指被遮擋、只偵測到手腕，不顯示也不射線
    MIN_FINGER_EXTEND_RATIO = 0.030

    # 🌟 arm link 歸屬的可信門檻
    # min_score 超過此值代表這隻手跟「贏家」的手臂連動其實很弱，
    # 歸屬結果不可信，改走 fallback（身體框包含判定）。
    # 原本的防呆門檻 1.5 太寬：施測者跨區、手臂被遮擋時，
    # 兒童以 1.2~1.4 的爛分數「贏了」也照樣被採信 → 假 Child HIT。
    ARM_LINK_ACCEPT_TH = 1.0
    # 🌟 新增：fallback 身體框外擴比例（佔框長邊）
    FALLBACK_BOX_EXPAND = 0.15
    # 🌟 新增：曖昧情況偏向施測者的分差門檻
    # 兩人的手臂連動分數接近時（Child 沒有贏過 Tester 這個差距以上），
    # 一律判給施測者。理由：施測者伸手進兒童區指物時，小朋友常緊鄰
    # 手旁，YOLO 對兒童手腕的估計會飄到施測者手附近、以些微分差搶贏
    # → 產生假的 Child 射線。臨床上「假的小朋友指向」比「漏掉一幀」
    # 更糟，故平手或險勝時偏向 Tester。
    TESTER_PRIORITY_MARGIN = 0.25
    # 🌟 新增：Child 認領的正向證據門檻
    # 兩人都在場時，一隻手要被判給 Child，Child 自己的手臂連動分數
    # 必須 <= 此值（有真實手臂證據）。防止施測者高舉指物的手落在
    # 兒童身體框內時，被 fallback 的「框包含」邏輯誤判給 Child。
    CHILD_CLAIM_TH = 1.0

    def _is_near_face(self, wrist_px: Tuple[int, int], yolo_people: List[dict]) -> bool:
        """
        檢查 MediaPipe 偵測到的「手腕」是否落在任何人的臉部關鍵點附近。
        若是，代表這是臉部誤判（人臉被誤認為手掌），應跳過。
        """
        wx, wy = float(wrist_px[0]), float(wrist_px[1])
        for person in yolo_people:
            # 🌟 修改：排斥半徑改用該人 body_scale 正規化（取地板值與比例放大的較大者）
            reject_radius = max(self.FACE_REJECT_RADIUS,
                                float(person.get("scale", 0.0)) * self.FACE_REJECT_SCALE_K)
            for kpt_idx in self.FACE_KPT_INDICES:
                if person["confs"][kpt_idx] > 0.35:
                    kx, ky = float(person["kpts"][kpt_idx][0]), float(person["kpts"][kpt_idx][1])
                    if math.hypot(wx - kx, wy - ky) < reject_radius:
                        return True
        return False

    def _smooth_hand_owner(self, wrist_px: Tuple[int, int], raw_owner: str, frame_w: int) -> str:
        """
        🌟 新增（問題1）：手部歸屬時間平滑 + 遲滯。
        以手腕位置找最近的既有 track（半徑 = 幀寬 * HAND_TRACK_DIST_RATIO），
        把本幀的 raw_owner 投進該 track 的投票視窗；
        只有當「相反 owner」票數佔比 >= HAND_OWNER_SWITCH_RATIO 時才切換，
        否則維持原本 owner，徹底消除邊界處綠/橘閃爍。
        """
        wx, wy = float(wrist_px[0]), float(wrist_px[1])
        match_radius = frame_w * self.HAND_TRACK_DIST_RATIO

        best_track, best_dist = None, float('inf')
        for track in self.hand_owner_tracks:
            # 🌟 同一幀內一個 track 只能被一隻手認領，
            # 避免邊界處兩隻手（施測者+兒童）距離近時互相污染投票
            if track.get("used_this_frame", False):
                continue
            d = math.hypot(wx - track["pos"][0], wy - track["pos"][1])
            if d < best_dist:
                best_dist, best_track = d, track

        if best_track is not None and best_dist <= match_radius:
            best_track["pos"] = (wx, wy)
            best_track["age"] = 0
            best_track["used_this_frame"] = True
            best_track["votes"].append(raw_owner)
            votes = best_track["votes"]
            opposite = "Child" if best_track["owner"] == "Tester" else "Tester"
            opp_ratio = sum(1 for v in votes if v == opposite) / len(votes)
            # 遲滯：相反證據要夠壓倒性（且視窗已累積夠多幀）才換主人
            if len(votes) >= 5 and opp_ratio >= self.HAND_OWNER_SWITCH_RATIO:
                old_owner = best_track["owner"]
                best_track["owner"] = opposite
                best_track["votes"] = deque(votes, maxlen=self.HAND_OWNER_VOTE_WIN)
                # 🌟 新增：歸屬翻轉時，立即清除舊主人的殘留射線
                # 此手先前以錯誤身分貢獻的射線方向已不可信；
                # 不清除的話，防閃爍的 hold 緩衝會讓錯色射線再拖 12 幀
                # （畫面上就是「標籤已改對、射線顏色還是錯的」殘影）。
                self.ray_history[old_owner]["origin"].clear()
                self.ray_history[old_owner]["vector"].clear()
                self.dwell_counters[old_owner] = 0
                self.hold_counters[old_owner] = 0
            return best_track["owner"]

        # 沒有匹配到 → 新的手，建立 track，首幀直接用 raw_owner
        new_track = {
            "pos": (wx, wy),
            "owner": raw_owner,
            "votes": deque([raw_owner], maxlen=self.HAND_OWNER_VOTE_WIN),
            "age": 0,
            "used_this_frame": True
        }
        self.hand_owner_tracks.append(new_track)
        return raw_owner

    def _age_hand_tracks(self) -> None:
        """🌟 新增（問題1）：每幀開始時老化 track 並重置本幀認領旗標，太久沒匹配到的刪除。"""
        for track in self.hand_owner_tracks:
            track["age"] += 1
            track["used_this_frame"] = False
        self.hand_owner_tracks = [t for t in self.hand_owner_tracks if t["age"] <= self.HAND_TRACK_MAX_AGE]

    def _validate_hand_geometry(self, hand_landmarks_list, FRAME_W: int, FRAME_H: int) -> bool:
        """
        幾何完整性驗證：排除以下三種情況
        1. 僅手腕可見、手指被遮擋（手腕到食指尖距離過短）
        2. 左手腕連接右手手指（跨手汙染）
        3. 受測者手腕連接施測者手指（跨人汙染）
        上述兩種跨汙染情況在畫面中表現為：手腕到指尖距離
        異常地長（超過幀寬 55%），因為實際跨越了兩個不同的手/人。
        """
        wri_x = hand_landmarks_list[self.WRIST].x * FRAME_W
        wri_y = hand_landmarks_list[self.WRIST].y * FRAME_H
        wri_pos = np.array([wri_x, wri_y])
        max_span = FRAME_W * self.MAX_HAND_SPAN_RATIO
        min_extend = FRAME_W * self.MIN_FINGER_EXTEND_RATIO

        # 🌟 修改：只用指尖做 span 檢查（MCP/PIP 距離本來就短，不需驗）
        # 跨人汙染的特徵是「手腕在一側，指尖跨到另一側」，span 極大
        for lm_idx in [self.IDX_TIP, self.MID_TIP]:
            lm_x = hand_landmarks_list[lm_idx].x * FRAME_W
            lm_y = hand_landmarks_list[lm_idx].y * FRAME_H
            lm_pos = np.array([lm_x, lm_y])
            if np.linalg.norm(lm_pos - wri_pos) > max_span:
                # 🌟 跨手/跨人汙染：指尖距離手腕過遠（> 55% 幀寬），拒絕此偵測
                return False

        # 檢查食指尖距手腕是否夠遠（手指有伸出來才顯示）
        idx_tip_x = hand_landmarks_list[self.IDX_TIP].x * FRAME_W
        idx_tip_y = hand_landmarks_list[self.IDX_TIP].y * FRAME_H
        idx_tip_pos = np.array([idx_tip_x, idx_tip_y])
        if np.linalg.norm(idx_tip_pos - wri_pos) < min_extend:
            # 🌟 手指被遮擋，只偵測到手腕：不顯示、不射線
            return False

        return True

    def reset_tracking(self):
        """🌟 批次模式：重置所有影片間狀態（保留 YOLO / MediaPipe 模型）"""
        # 🌟 修正：不歸零，改為加大偏移（10,000 秒）
        #    MediaPipe VIDEO 模式要求 timestamp 單調遞增；若歸零而 mp_hands 物件不變，
        #    下一支影片的第一個 timestamp（33ms）< 上一支影片末尾 → 拋出 monotonic 錯誤。
        #    加 10,000,000ms 的跳躍確保跨影片永遠遞增，遠超任何影片實際長度。
        self.timestamp_ms += 10_000_000
        self._ts_base = self.timestamp_ms  # 🌟 新增：記錄此影片的 timestamp 起點，供 elapsed_ms 模式使用
        self.dwell_counters = {"Child": 0, "Tester": 0}
        self.hold_counters  = {"Child": 0, "Tester": 0}
        self.ray_history = {
            "Child":  {"origin": deque(maxlen=self.ray_history["Child"]["origin"].maxlen),
                       "vector": deque(maxlen=self.ray_history["Child"]["vector"].maxlen)},
            "Tester": {"origin": deque(maxlen=self.ray_history["Tester"]["origin"].maxlen),
                       "vector": deque(maxlen=self.ray_history["Tester"]["vector"].maxlen)},
        }
        self.track_owner_votes  = {}
        self.hand_owner_tracks = []  # 跨影片清空手部歸屬追蹤器
        self.last_child_pointing_active  = False  # 跨影片重置
        self.last_child_pointing_stable  = False  # 🌟 新增（P0-2）：跨影片重置
        self.last_tester_head_box        = None   # 🌟 新增（A1）：跨影片重置
        # 🌟 新增（P3-1）：跨影片重置指尖快取
        self.last_pointing_tip   = {"Child": None, "Tester": None}
        self.last_pointing_scale = {"Child": 0.0, "Tester": 0.0}
        self.last_hands_too_close = False  # 🌟 新增（P5-1）：跨影片重置
        print(">>> [InteractionEngine] tracking 狀態已重置")

    def analyze_interaction(self, frame: np.ndarray, yolo_boxes: List[Tuple[float, float, float, float]],
                            elapsed_ms: Optional[int] = None,
                            draw_frame: Optional[np.ndarray] = None) -> bool:
        # ============================================================
        # 🌟 修改（P6-5：推論與繪圖分離）
        # 原本所有繪圖都直接畫在傳進來的 frame 上，而且畫在推論之前：
        #   - YOLO-Pose 追蹤前已畫上分隔線、ZONE 文字、目標框；
        #   - MediaPipe 手部偵測前又多了人體框；
        #   - 手指關節的彩色圓點畫完之後，才做膚色比例檢查（讀手指像素）。
        # 呼叫端（hurry/main.py、main.py）傳入的也是已畫上目標框／牌子框的
        # display_frame。模型等於在看被框線、文字覆蓋過的畫面。
        # 現在：frame 只拿來推論（不會被修改）；所有繪圖畫在 canvas 上。
        #   - 有給 draw_frame：畫在 draw_frame（呼叫端的 display_frame）。
        #   - 沒給：複製一份 frame 做推論，繪圖照舊畫在傳入的 frame 上
        #     （相容舊呼叫方式，但推論同樣吃乾淨畫面）。
        # ============================================================
        if draw_frame is None:
            canvas = frame
            frame = frame.copy()
        else:
            if draw_frame.shape[:2] != frame.shape[:2]:
                raise ValueError("draw_frame 與 frame 尺寸不同，座標會對不上")
            canvas = draw_frame
        FRAME_H, FRAME_W = frame.shape[:2]
        DIVIDER_X = int(FRAME_W * self.divider_ratio)
        child_hit_target = False
        # 🌟 新增（A1）：每幀先歸零，稍後在人物去重完成後重新計算
        self.last_tester_head_box = None
        # 🌟 新增（P3-1）：每幀先清空指尖快取，避免沿用上一幀的位置做接觸判定。
        # （射線歷史有 hold 緩衝會跨幀保留，指尖位置不能跟著沿用——
        #   手已經移開時再用舊指尖判斷「有沒有碰到」會得到錯的答案。）
        self.last_pointing_tip = {"Child": None, "Tester": None}
        self.last_pointing_scale = {"Child": 0.0, "Tester": 0.0}
        # 🌟 新增（P5-1）：每幀先放行，稍後在人物去重完成後重算
        self.last_hands_too_close = False

        # 🌟 新增（問題1）：每幀老化手部歸屬 track
        self._age_hand_tracks()

        cv2.line(canvas, (DIVIDER_X, 0), (DIVIDER_X, FRAME_H), (255, 255, 255), 2)
        cv2.putText(canvas, "TESTER ZONE", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, self.C_TESTER, 2)
        cv2.putText(canvas, "CHILD ZONE", (DIVIDER_X + 10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, self.C_CHILD, 2)

        for (yx1, yy1, yx2, yy2) in yolo_boxes:
            cv2.rectangle(canvas, (int(yx1), int(yy1)), (int(yx2), int(yy2)), (255, 255, 255), 2)
            self.draw_dashed_rectangle(canvas, (int(yx1)-20, int(yy1)-20), (int(yx2)+20, int(yy2)+20), (150, 150, 150), 2)

        yolo_people = []
        # 🌟 修改：conf 0.5 → 0.3，施測者背對鏡頭或兒童被桌子遮擋時信心度不足 0.5 會整人消失
        pose_results = self.model_human.track(frame, persist=True, imgsz=640, conf=0.3, verbose=False)

        tester_present = False
        child_present = False

        if pose_results and len(pose_results) > 0 and pose_results[0].keypoints is not None:
            kpts_all = pose_results[0].keypoints.xy.cpu().numpy()
            confs_all = pose_results[0].keypoints.conf.cpu().numpy()
            boxes_all = pose_results[0].boxes.xyxy.cpu().numpy()

            track_ids = None
            if pose_results[0].boxes.id is not None:
                track_ids = pose_results[0].boxes.id.cpu().numpy()

            for i in range(len(boxes_all)):
                kpts, confs = kpts_all[i], confs_all[i]

                if confs[5] > 0.4 and confs[6] > 0.4:
                    true_body_x = (kpts[5][0] + kpts[6][0]) / 2
                elif confs[5] > 0.4:
                    true_body_x = kpts[5][0]
                elif confs[6] > 0.4:
                    true_body_x = kpts[6][0]
                else:
                    true_body_x = (boxes_all[i][0] + boxes_all[i][2]) / 2

                raw_owner = "Tester" if true_body_x < DIVIDER_X else "Child"

                track_id = int(track_ids[i]) if track_ids is not None else None
                if track_id is not None:
                    if track_id not in self.track_owner_votes:
                        self.track_owner_votes[track_id] = deque(maxlen=self.owner_vote_window)
                    self.track_owner_votes[track_id].append(raw_owner)
                    votes = self.track_owner_votes[track_id]
                    tester_votes = sum(1 for v in votes if v == "Tester")
                    owner = "Tester" if tester_votes * 2 >= len(votes) else "Child"
                else:
                    owner = raw_owner

                body_scale = self.estimate_body_scale(kpts, confs, boxes_all[i])
                yolo_people.append({"owner": owner, "box": boxes_all[i], "kpts": kpts, "confs": confs, "scale": body_scale})

            # ============================================================
            # 🌟 新增（防止大人的手被判成小朋友的手）：幽靈人物去重
            # YOLO-Pose 有時會把「伸長的手臂」誤偵測成第二個人，
            # 其中心點落在兒童區 → 被標成第二個 Child →
            # 施測者的手與這個幽靈 Child 連動最強 → 誤判成小朋友的手。
            # 真人與幽靈的差異：真人有清晰的頭部關鍵點（鼻/眼/耳）。
            # 場景中最多一位施測者＋一位兒童，每個 owner 只保留
            # 「頭部關鍵點信心總和最高（同分取框面積大者）」的一位，
            # 其餘視為幽靈偵測，不畫框、不參與手部歸屬。
            # ============================================================
            if len(yolo_people) > 1:
                best_by_owner = {}
                for person in yolo_people:
                    head_conf = float(np.sum(person["confs"][0:5]))
                    bx = person["box"]
                    area = float((bx[2] - bx[0]) * (bx[3] - bx[1]))
                    rank = (head_conf, area)
                    key = person["owner"]
                    if key not in best_by_owner or rank > best_by_owner[key][0]:
                        best_by_owner[key] = (rank, person)
                yolo_people = [v[1] for v in best_by_owner.values()]

            # 🌟 新增（A1）：去重之後才算頭部框，確保取到的是真人而非幽靈偵測
            self.last_tester_head_box = self._compute_head_box(yolo_people, "Tester")

            # 🌟 新增（P5-1）：同樣在去重之後才算雙手距離，
            # 否則幽靈人物的假手腕會讓距離無故變小、誤擋真指向。
            self.last_hands_too_close = self.compute_hands_too_close(yolo_people)

            # 存在旗標與繪製（只針對去重後的真人）
            for person in yolo_people:
                owner = person["owner"]
                if owner == "Tester": tester_present = True
                if owner == "Child": child_present = True

                color = self.C_TESTER if owner == "Tester" else self.C_CHILD
                bx1, by1, bx2, by2 = map(int, person["box"])
                cv2.rectangle(canvas, (bx1, by1), (bx2, by2), color, 2)
                cv2.putText(canvas, f"Body: {owner}", (bx1, by1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

        if not tester_present and not child_present:
            return child_hit_target

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

        if elapsed_ms is not None:
            # 🌟 修正：elapsed_ms 為當前影片內部時間（從 0 起算），
            #          加上 _ts_base 確保跨影片 timestamp 單調遞增
            self.timestamp_ms = self._ts_base + elapsed_ms
        else:
            self.timestamp_ms += 33

        hand_result = self.mp_hands.detect_for_video(mp_image, self.timestamp_ms)

        current_frame_pointing = {"Child": False, "Tester": False}
        candidate_rays = {}
        pointing_owners = set()

        # 🌟 新增（P6-6）：本幀所有 MediaPipe 手（像素座標）與「歸給兒童、
        # 有送進手勢判定」的手的索引，迴圈結束後用來量兩手最近指距。
        _mp_hands_px = []
        _mp_child_idx = []
        if hand_result.hand_landmarks:
            handedness_list = hand_result.handedness if hand_result.handedness else []
            _mp_hands_px = [np.array([[lm.x * FRAME_W, lm.y * FRAME_H] for lm in hl], dtype=float)
                            for hl in hand_result.hand_landmarks]

            for hand_idx, hand_landmarks_list in enumerate(hand_result.hand_landmarks):
                p_wri = (int(hand_landmarks_list[self.WRIST].x * FRAME_W), int(hand_landmarks_list[self.WRIST].y * FRAME_H))
                p_mcp = (int(hand_landmarks_list[self.IDX_MCP].x * FRAME_W), int(hand_landmarks_list[self.IDX_MCP].y * FRAME_H))
                p_idx = (int(hand_landmarks_list[self.IDX_TIP].x * FRAME_W), int(hand_landmarks_list[self.IDX_TIP].y * FRAME_H))

                # ============================================================
                # 🌟 修改 3：臉部關鍵點排斥
                # 若「手腕」位置在任何人的鼻/眼/耳附近 90px 內，
                # 代表 MediaPipe 把臉誤判為手掌，直接跳過此偵測結果。
                # ============================================================
                if self._is_near_face(p_wri, yolo_people):
                    continue

                hand_side: Optional[str] = None
                if hand_idx < len(handedness_list) and len(handedness_list[hand_idx]) > 0:
                    label = handedness_list[hand_idx][0].category_name
                    if label == "Left":
                        hand_side = "left"
                    elif label == "Right":
                        hand_side = "right"

                best_owner = self._raw_hand_owner(p_wri, yolo_people, DIVIDER_X,
                                                  tester_present, child_present)
                if best_owner is None:
                    continue  # 孤兒手或無正向證據：不指派 owner、不畫骨架、不形成射線

                # ============================================================
                # 🌟 新增（問題1）：歸屬時間平滑
                # 上面所有邏輯得到的是「本幀 raw owner」；
                # 交給追蹤器做跨幀投票 + 遲滯，邊界處不再逐幀翻轉。
                # ============================================================
                best_owner = self._smooth_hand_owner(p_wri, best_owner, FRAME_W)

                # 🌟 修改：幾何驗證在繪製之前
                # 只有通過驗證（手指清晰可見、無跨手/跨人汙染）才繪製標籤與關鍵點
                if not self._validate_hand_geometry(hand_landmarks_list, FRAME_W, FRAME_H):
                    continue

                # 🌟 新增（P6-3）：同一隻手的 3D world landmarks（取不到時為 None → 走 2D）
                _world = None
                _wl = getattr(hand_result, "hand_world_landmarks", None)
                if _wl and hand_idx < len(_wl) and len(_wl[hand_idx]) == 21:
                    _world = np.array([[p.x, p.y, p.z] for p in _wl[hand_idx]], dtype=float)

                if best_owner == "Child":
                    _mp_child_idx.append(hand_idx)   # 🌟 新增（P6-6）
                    if self.CHILD_HAND_CROP:
                        continue   # 🌟 新增（P6-7）：兒童的手改由下方裁切偵測提供

                self._evaluate_hand(canvas, frame, hand_landmarks_list, _world, best_owner,
                                    yolo_people, FRAME_W, FRAME_H,
                                    current_frame_pointing, candidate_rays)

        # 🌟 新增（P6-7）：兒童的手——裁兒童手臂區域放大後另外偵測
        if self.CHILD_HAND_CROP:
            for _lms, _world in self._detect_child_hands_crop(frame, yolo_people):
                # 🌟 新增（P6-8）：裁切到的手也要過全畫面同一套歸屬規則，判給兒童才算。
                # 施測者的手伸到兒童面前時，兒童手腕被擋住、骨架手腕飄到施測者手上，
                # 只看「靠近兒童手腕」會把施測者的手當成兒童的（測試組 64-S4 誤報）。
                _p_wri = (int(_lms[self.WRIST].x * FRAME_W), int(_lms[self.WRIST].y * FRAME_H))
                if self._raw_hand_owner(_p_wri, yolo_people, DIVIDER_X,
                                        tester_present, child_present) != "Child":
                    continue
                self._evaluate_hand(canvas, frame, _lms, _world, "Child",
                                    yolo_people, FRAME_W, FRAME_H,
                                    current_frame_pointing, candidate_rays)

        # 🌟 新增（P6-6）：MediaPipe 量得到兩手指距時以它為準，否則沿用骨架結果
        self.last_hands_too_close = self._decide_hands_too_close(
            self.last_hands_too_close, self._mp_child_hand_gap(_mp_hands_px, _mp_child_idx))

        # ============================================================
        # 🌟 修改（問題2：射線/骨架閃爍 → 一次指向被算成多次）
        # 啟用 dwell / hold 機制（原本宣告了但沒接上）：
        # - Dwell：連續指向 >= DWELL_FRAMES 幀才開始顯示射線，
        #   濾掉單幀誤判的瞬間閃現。
        # - Hold：指向中斷後保留 HOLD_FRAMES 幀緩衝，
        #   MediaPipe 短暫掉偵測不會讓射線消失又出現，
        #   同一次指向動作維持連續、不會被切成多次事件。
        # ============================================================
        for owner in ["Tester", "Child"]:
            if current_frame_pointing[owner]:
                self.dwell_counters[owner] += 1
                self.hold_counters[owner] = self._stride_frames(self.HOLD_FRAMES)
                if owner in candidate_rays:
                    self.ray_history[owner]["origin"].append(candidate_rays[owner]['origin'])
                    self.ray_history[owner]["vector"].append(candidate_rays[owner]['vec'])
            else:
                if self.hold_counters[owner] > 0:
                    # 短暫掉偵測：進入 hold 緩衝，保留射線歷史，不清空
                    self.hold_counters[owner] -= 1
                    # 🌟 修改（P0-1）：中斷即歸零 dwell。
                    # 原本 dwell 在 hold 期間不歸零，導致零星閃爍可透過 hold 緩衝
                    # 慢慢「累積」到 DWELL_FRAMES 門檻，讓不連續的偵測被算成有效指向。
                    # 修正後：hold 只保留射線（供平滑顯示），不保留 dwell 計數，
                    # 必須重新連續達到 DWELL_FRAMES 幀才能再次觸發。
                    self.dwell_counters[owner] = 0
                else:
                    # 緩衝耗盡 → 指向動作真正結束，重置
                    self.dwell_counters[owner] = 0
                    self.ray_history[owner]["origin"].clear()
                    self.ray_history[owner]["vector"].clear()

            if self.dwell_counters[owner] >= self._stride_frames(self.DWELL_FRAMES) \
                    and self.hold_counters[owner] > 0:
                pointing_owners.add(owner)

        # 🌟 新增：記錄「小朋友指向射線存在」訊號（與是否指中物品無關）
        # 供 Stage 8 等「只要有指的動作就計分」的關卡使用
        child_ray_active = (
            "Child" in pointing_owners and len(self.ray_history["Child"]["vector"]) > 0
        )
        self.last_child_pointing_active = child_ray_active

        # 🌟 新增（P0-2）：Stage 8 嚴格版旗標
        # 在 last_child_pointing_active 基礎上加三道篩選：
        #   1. 連續幀數 >= S8_MIN_DWELL_FRAMES（排除短暫驚訝反應）
        #   2. 射線方向穩定（排除隨機掃動）
        #   3. 🌟 新增（P5-2）：雙手沒有靠在一起（與其他關卡的 P5-1 一致）
        self.last_child_pointing_stable = self._compute_child_pointing_stable(child_ray_active)

        # ============================================================
        # 🌟 修改（視覺分離）：射線繪圖與碰撞判定拆成兩個 Pass。
        #
        # Pass 1（繪圖）：只要 hold 緩衝尚在就保持射線可見。
        #   P0-1 修正後 hold 期間 dwell 歸零、pointing_owners 不含此 owner，
        #   原本射線在短暫掉偵測時會立刻消失造成視覺閃爍。
        #   繪圖條件改為「hold > 0」，讓 hold 緩衝期間射線仍順暢顯示，
        #   展示給臨床人員看時不會誤以為系統失效。
        #
        # Pass 2（碰撞）：嚴格依 pointing_owners（dwell >= DWELL_FRAMES）。
        #   精準率與 P0-1 修正後完全一致，繪圖分離不引入任何新的假陽性。
        # ============================================================

        # ── Pass 1：視覺繪圖（hold 緩衝期間保持射線平滑可見）──
        for owner in ["Tester", "Child"]:
            if self.hold_counters[owner] > 0 and len(self.ray_history[owner]["vector"]) > 0:
                avg_origin = np.mean(self.ray_history[owner]["origin"], axis=0)
                avg_vector = self._robust_average_vector(list(self.ray_history[owner]["vector"]))
                avg_ox, avg_oy = int(avg_origin[0]), int(avg_origin[1])
                hand_color = self.C_CHILD if owner == "Child" else self.C_TESTER
                if np.linalg.norm(avg_vector) > 0:
                    unit_vec = avg_vector / np.linalg.norm(avg_vector)
                    # 🌟 修復：射線長度 150 -> 1500（原截斷導致數字遺失）
                    end_point = np.array([avg_ox, avg_oy]) + unit_vec * 1500
                    self.draw_25d_laser(canvas, (avg_ox, avg_oy), (int(end_point[0]), int(end_point[1])), hand_color)

        # ── Pass 2：碰撞判定（pointing_owners 嚴格門檻）──
        # 🌟 P0-3：射線有效長度上限 = 0.6 × 畫面對角線（計算一次，兩個 owner 共用）
        max_ray_t = 0.6 * math.hypot(FRAME_W, FRAME_H)

        # ── Tester：維持原邏輯（只畫框，不參與任何計分）──
        if "Tester" in pointing_owners and len(self.ray_history["Tester"]["vector"]) > 0:
            avg_origin = np.mean(self.ray_history["Tester"]["origin"], axis=0)
            avg_vector = self._robust_average_vector(list(self.ray_history["Tester"]["vector"]))
            avg_ox, avg_oy = int(avg_origin[0]), int(avg_origin[1])
            if np.linalg.norm(avg_vector) > 0:
                unit_vec = avg_vector / np.linalg.norm(avg_vector)
                for (yx1, yy1, yx2, yy2) in yolo_boxes:
                    if self.ray_intersects_box((avg_ox, avg_oy), unit_vec,
                                               (yx1, yy1, yx2, yy2), max_t=max_ray_t):
                        cv2.rectangle(canvas, (int(yx1), int(yy1)), (int(yx2), int(yy2)),
                                      self.C_TESTER, 5)
                        break

        # ── Child：判定抽到 resolve_child_pointing_hit()，這裡只負責繪圖 ──
        # 🌟 修改（P1-3）：依 CLAUDE.md「推論與繪圖分離」原則，把唯一會影響
        # 計分的那條判定拉成純運算方法，才有辦法在沒有 YOLO / MediaPipe
        # 模型的情況下寫確定性單元測試（見 tests/test_pointing_stability.py）。
        child_hit_target, hit_box, hit_origin, _ = self.resolve_child_pointing_hit(
            pointing_owners, yolo_boxes, max_ray_t)
        if child_hit_target and hit_box is not None and hit_origin is not None:
            yx1, yy1, yx2, yy2 = hit_box
            cv2.putText(canvas, "Child HIT!", (hit_origin[0], hit_origin[1] - 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, self.C_CHILD, 3)
            cv2.rectangle(canvas, (int(yx1), int(yy1)), (int(yx2), int(yy2)), self.C_CHILD, 5)

        return child_hit_target

    def _compute_child_pointing_stable(self, child_ray_active: bool) -> bool:
        """Stage 8 嚴格版指向旗標（P0-2）——純運算，不繪圖。

        四個條件全部成立才為 True：
          1. 小朋友的指向射線存在（child_ray_active）
          2. 🌟 新增（P5-2）：雙手沒有靠在一起（last_hands_too_close 為 False）
          3. 射線方向穩定（各幀與均值夾角 < S8_DIR_STABLE_DEG）
          4. 連續幀數 >= S8_MIN_DWELL_FRAMES

        第 2 條是 P5-2 補上的。P5-1 的雙手靠近否決原本只接在
        resolve_child_pointing_hit（其他關卡的命中判定），Stage 8 走這支旗標，
        一直沒有這道否決。2026-12-16 逐格量測：78-S8、103-S8 的誤報發生當下
        last_hands_too_close 皆為 True，卻仍被計次。
        """
        if not child_ray_active:
            return False
        if self.last_hands_too_close:
            return False
        dir_stable = self._is_ray_dir_stable("Child", max_deg=self.S8_DIR_STABLE_DEG)
        dwell_ok = self.dwell_counters["Child"] >= self._stride_frames(self.S8_MIN_DWELL_FRAMES)
        return bool(dir_stable and dwell_ok)

    def resolve_child_pointing_hit(self, pointing_owners, yolo_boxes, max_ray_t):
        """🌟 新增（P1-3）：小朋友「指向命中目標物」判定——純運算，不繪圖。

        回傳 (hit, box, origin, unit_vec)：
          hit      -- 是否命中（即 analyze_interaction 的回傳值）
          box      -- 命中的那個 YOLO 框；未命中為 None
          origin   -- 平滑後的射線起點 (x, y)；連射線都不成立時為 None
          unit_vec -- 平滑後的射線單位向量；連射線都不成立時為 None

        依序四道關卡，任一不過就不算命中：
          1. dwell 已達門檻（"Child" in pointing_owners）
          2. 射線歷史非空
          3. 🌟 射線方向穩定（各幀與均值夾角 < POINTING_DIR_STABLE_DEG）
          4. 平滑後的射線在 max_ray_t 長度內打中某個 YOLO 框

        第 3 關是 P1-3 新增的。在此之前只有第 1 關的 dwell，而 dwell 只能
        證明「食指伸出的手勢維持了幾幀」，不能證明「手臂有停住瞄準」——
        揮手橫掃一樣能把 dwell 累滿，掃過哪個框就報哪個框。
        Stage 8 早已用同一個 _is_ray_dir_stable() 擋這件事（P0-2），
        其餘關卡一直沒有。
        """
        none4 = (False, None, None, None)
        if "Child" not in pointing_owners:
            return none4
        # 🌟 新增（P5-1）：雙手靠在一起就不判定指向。
        # 放在最前面：這是「這個手勢根本不該被視為指向」的否決，
        # 與後面「射線有沒有打到東西」是不同層級的問題。
        if self.last_hands_too_close:
            return none4
        # origin 與 vector 在 dwell 迴圈中成對 append，長度理應相同；
        # 這裡兩個都檢查，是為了讓這個公開方法即使被單獨呼叫（單元測試、
        # 未來其他呼叫端）也不會走進 np.mean([]) 產生 nan 起點。
        if len(self.ray_history["Child"]["vector"]) == 0 \
                or len(self.ray_history["Child"]["origin"]) == 0:
            return none4
        if not self._is_ray_dir_stable("Child", max_deg=self.POINTING_DIR_STABLE_DEG):
            return none4

        avg_origin = np.mean(self.ray_history["Child"]["origin"], axis=0)
        avg_vector = self._robust_average_vector(list(self.ray_history["Child"]["vector"]))
        if float(np.linalg.norm(avg_vector)) <= 0:
            return none4
        unit_vec = avg_vector / np.linalg.norm(avg_vector)
        origin = (int(avg_origin[0]), int(avg_origin[1]))

        for (yx1, yy1, yx2, yy2) in yolo_boxes:
            exact_box = (yx1, yy1, yx2, yy2)
            if not self.ray_intersects_box(origin, unit_vec, exact_box, max_t=max_ray_t):
                continue
            # 🌟 新增（P3-1）：第 5、6 關——接觸否決與瞄準閘
            if self._is_touching_box(exact_box, origin):
                continue
            if self._aim_error_deg(origin, unit_vec, exact_box) > self.POINTING_AIM_MAX_DEG:
                continue
            return True, exact_box, origin, unit_vec
        return False, None, origin, unit_vec

    def _is_touching_box(self, box, origin, owner: str = "Child") -> bool:
        """🌟 新增（P3-1）：判斷這隻手是否已經「碰到／抓著」這個框裡的東西。

        依判定原則，有接觸或抓取就不算指向。三種情況皆視為接觸：
          1. 射線起點（手腕）落在框內
          2. 食指尖落在框內
          3. 食指尖到框的最短距離 < POINTING_MIN_GAP_SCALE × 手掌尺度

        第 3 條用「手掌尺度」而非固定像素，才能在小孩靠近／遠離鏡頭、
        手在畫面上忽大忽小時維持同一個實際距離標準。

        手掌尺度取不到（last_pointing_scale[owner] 為 0，例如這個方法被單獨呼叫
        或該幀沒有更新）時，只做第 1、2 條的框內判定——無法量測不等於
        判定為接觸，避免製造漏偵。
        """
        x1, y1, x2, y2 = box
        ox, oy = origin
        if x1 <= ox <= x2 and y1 <= oy <= y2:
            return True
        tip = self.last_pointing_tip.get(owner)
        if tip is None:
            return False
        tx, ty = tip
        if x1 <= tx <= x2 and y1 <= ty <= y2:
            return True
        scale = self.last_pointing_scale.get(owner, 0.0)
        if scale <= 0:
            return False
        gap = float(np.hypot(max(x1 - tx, 0, tx - x2), max(y1 - ty, 0, ty - y2)))
        return gap < self.POINTING_MIN_GAP_SCALE * scale

    def _evaluate_hand(self, canvas, frame, hand_landmarks_list, world, owner,
                       yolo_people, FRAME_W, FRAME_H, current_frame_pointing, candidate_rays) -> None:
        """單隻手：繪製 → 手勢判定 → 通過則登錄射線候選。

        🌟 P6-7 從 analyze_interaction 的手部迴圈抽出，整張畫面的手（施測者）
        與兒童裁切區的手共用同一套流程。行為與抽出前相同。
        """
        p_wri = (int(hand_landmarks_list[self.WRIST].x * FRAME_W), int(hand_landmarks_list[self.WRIST].y * FRAME_H))
        p_idx = (int(hand_landmarks_list[self.IDX_TIP].x * FRAME_W), int(hand_landmarks_list[self.IDX_TIP].y * FRAME_H))

        hand_color = self.C_CHILD if owner == "Child" else self.C_TESTER
        cv2.putText(canvas, f"[{owner}]", (p_wri[0], p_wri[1]+30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, hand_color, 2)
        for pt in [4, 8, 12, 16, 20]:
            cv2.circle(canvas, (int(hand_landmarks_list[pt].x * FRAME_W), int(hand_landmarks_list[pt].y * FRAME_H)), 5, hand_color, -1)

        hand_lms = LegacyHandLms(hand_landmarks_list)

        # 🌟 新增（B1）：取出這隻手所屬人物的前臂向量，供共線性檢查
        _arm_vec = None
        for _p in yolo_people:
            if _p["owner"] == owner:
                _arm_vec = self._forearm_vector(_p, p_wri)
                break

        idx_angle = self.is_valid_pointing(hand_lms, FRAME_W, FRAME_H, owner,
                                           frame=frame, arm_vec=_arm_vec, world=world)
        if idx_angle is None:
            # 🌟 新增：指向除錯顯示——射線沒形成時，在手旁標出被哪一關擋掉
            # （例：align=方向不齊、mid/rng=中指未彎、skin-finger=食指非皮膚）
            if self.POINTING_DEBUG and getattr(self, 'last_reject_reason', None):
                cv2.putText(canvas, f"x {self.last_reject_reason}",
                            (p_wri[0] + 12, p_wri[1] + 55),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2)
            return

        current_frame_pointing[owner] = True
        # 🌟 新增（P3-1）：記下食指尖與手掌尺度，供 Pass 2 的接觸判定使用。
        # 手掌尺度 = 手腕→中指掌指關節，與 is_valid_pointing 內的 scale 同一把尺。
        self.last_pointing_tip[owner] = p_idx
        self.last_pointing_scale[owner] = self._hand_scale(
            np.array([hand_landmarks_list[self.WRIST].x * FRAME_W,
                      hand_landmarks_list[self.WRIST].y * FRAME_H]),
            np.array([hand_landmarks_list[self.MID_MCP].x * FRAME_W,
                      hand_landmarks_list[self.MID_MCP].y * FRAME_H]))
        # 🌟 修改（問題4）：射線一律「手腕 → 食指尖」
        # 方向 = 食指尖 - 手腕；起點也改為手腕（原為食指 MCP）
        raw_vec = np.array(p_idx) - np.array(p_wri)

        if owner in candidate_rays:
            if idx_angle < candidate_rays[owner]['angle']:
                candidate_rays[owner] = {'origin': p_wri, 'vec': raw_vec, 'angle': idx_angle}
        else:
            candidate_rays[owner] = {'origin': p_wri, 'vec': raw_vec, 'angle': idx_angle}

    def _raw_hand_owner(self, p_wri, yolo_people, DIVIDER_X: int,
                        tester_present: bool, child_present: bool) -> Optional[str]:
        """這隻手（以手腕像素座標表示）本幀該歸誰：'Tester' / 'Child'，無法可靠歸屬時回傳 None。

        🌟 抽出（P6-8）：原本寫在 analyze_interaction 的手部迴圈裡；
        全畫面偵測的手與裁切偵測的手（P6-7）共用同一套歸屬規則，
        避免裁切路徑只看「靠不靠近兒童手腕」就把施測者伸過來的手當成兒童的。
        不含跨幀平滑（_smooth_hand_owner 有狀態，只給全畫面的手用）。
        """
        # ============================================================
        # 🌟 修改 4：跨區歸屬需有可見手臂關鍵點（手腕或手肘）
        #
        # 問題根因分析：
        # - 舊版 Zone Penalty (+0.8)：懲罰了施測者真正跨區指物的情況，
        #   導致「施測者手入兒童區 → 被誤歸兒童」。
        # - 本次改回純 arm link score 判斷，但加入跨區可見性防線：
        #   若某人要跨越分割線認領一隻手，其 YOLO 手腕或手肘關鍵點
        #   必須有足夠信心度（> 0.35）。
        #
        # 效果：
        # ✓ 施測者手入兒童區：施測者手臂伸出，YOLO 能看到手腕/手肘 → 允許跨區
        # ✓ 兒童手在兒童區：施測者手腕在施測者區，距離大 → arm link score 高 → 兒童贏
        # ✓ 施測者體型大造成 arm link 誤勝：若施測者手腕不可見且跨區，直接拒絕
        # ============================================================
        wrist_in_tester_zone = (p_wri[0] < DIVIDER_X)

        best_owner, min_score = None, float('inf')
        owner_scores: Dict[str, float] = {}  # 🌟 新增：各 owner 的最佳手臂連動分數（供 Child 證據檢查）
        for person in yolo_people:
            person_in_tester_zone = (person["owner"] == "Tester")
            is_cross_zone = (wrist_in_tester_zone != person_in_tester_zone)

            # 🌟 修改：手臂歸屬不再信任 MediaPipe handedness
            # 第三人稱（非自拍）攝影機下，MediaPipe 的 Left/Right 常被標反，
            # 會選錯手臂側(5/7/9 vs 6/8/10) → arm link score 算錯 → 歸錯人。
            # 改為「一律計算左右兩側取最小」，對 handedness 翻轉完全免疫。
            score_r = self.calculate_arm_link_score(p_wri, person["kpts"], person["confs"], "right", person["scale"])
            score_l = self.calculate_arm_link_score(p_wri, person["kpts"], person["confs"], "left", person["scale"])
            score = min(score_r, score_l)
            # 跨區可見性檢查：任一手腕或手肘可見即可
            if is_cross_zone:
                arm_visible = (person["confs"][10] > 0.35 or person["confs"][8] > 0.35 or
                               person["confs"][9] > 0.35 or person["confs"][7] > 0.35)
                if not arm_visible:
                    score = float('inf')  # 手臂不可見，拒絕跨區

            if score < owner_scores.get(person["owner"], float('inf')):
                owner_scores[person["owner"]] = score  # 🌟 記錄各 owner 最佳分數

            if score < min_score:
                min_score = score
                best_owner = person["owner"]

        # ============================================================
        # 🌟 修改（防止大人的指向被誤判成小朋友的指向）：
        # 舊防呆邏輯只看手腕在分界線哪一邊——手腕在兒童區就判 Child。
        # 施測者側身跨區指物、手臂關鍵點被自己身體遮擋時：
        #   跨區可見性檢查 → 施測者分數 = inf
        #   兒童以爛分數勝出或 arm link 全失敗 → 手腕在兒童區 → 誤判 Child
        #   → 產生假的 Child HIT！
        # 新邏輯：arm link 不可信時，改看手腕落在誰的「外擴身體框」內：
        #   - 只落在一人框內 → 歸那個人（施測者前傾時她的大框會涵蓋跨區手）
        #   - 落在多人框內 → 取身體框中心較近者
        #   - 誰的框都不包含 → 孤兒手，無法可靠歸屬 → 直接跳過（不標記、不射線）
        # ============================================================
        if min_score > self.ARM_LINK_ACCEPT_TH or best_owner is None:
            fallback_owner, fallback_dist = None, float('inf')
            for person in yolo_people:
                bx1, by1, bx2, by2 = person["box"]
                m = self.FALLBACK_BOX_EXPAND * max(bx2 - bx1, by2 - by1)
                if (bx1 - m) <= p_wri[0] <= (bx2 + m) and (by1 - m) <= p_wri[1] <= (by2 + m):
                    cx, cy = (bx1 + bx2) / 2.0, (by1 + by2) / 2.0
                    d = math.hypot(p_wri[0] - cx, p_wri[1] - cy)
                    if d < fallback_dist:
                        fallback_dist, fallback_owner = d, person["owner"]
            if fallback_owner is not None:
                best_owner = fallback_owner
            elif (not child_present) and tester_present and p_wri[0] >= DIVIDER_X:
                # 🌟 兒童身體漏偵測補償：單一施測者場景、手在兒童區、
                # 與施測者無連動、也不在施測者身體框內 → 極可能是
                # YOLO 漏偵測的兒童的手，歸 Child（原補償邏輯移到此處，
                # 不再覆蓋 fallback 依身體框做出的 Tester 判定）
                best_owner = "Child"
            else:
                return None  # 孤兒手：不指派 owner、不畫骨架、不形成射線

        # 單人場景防呆
        # 🌟 修改：移除舊的「單一施測者 + 手在兒童區 + 連動弱 → 強制翻 Child」邏輯。
        # 該邏輯會覆蓋上方 fallback 依身體框做出的 Tester 判定，
        # 讓「施測者跨區伸手但手臂被遮擋」再度被誤判成 Child。
        # 兒童身體漏偵測的補償已移至 fallback 的孤兒手分支
        # （與施測者無連動、也不在其身體框內時，才歸 Child）。
        if not tester_present and child_present:
            best_owner = "Child"

        # ============================================================
        # 🌟 新增（防止施測者高舉的手被誤判給小朋友）：
        # Child 認領需有「正向手臂證據」。
        # 情境：施測者指遠物時手高舉、剛好落在兒童身體框內
        # （兒童雙手放下、沒有在指）→ 手臂連動兩邊都弱 →
        # fallback 依框包含判給 Child → 假的 Child 射線。
        # 規則：兩人都在場、手被判給 Child、但 Child 自己的
        # 手臂連動分數 > CHILD_CLAIM_TH（無真實證據）時：
        #   - 施測者連動可信 → 改判 Tester
        #   - 兩邊都沒證據 → 整隻手跳過（不標記、不射線）
        # 兒童真的指物時手臂會舉起、腕/肘關鍵點可見 → 分數低 → 不受影響
        # ============================================================
        if (best_owner == "Child" and tester_present and child_present
                and owner_scores.get("Child", float('inf')) > self.CHILD_CLAIM_TH):
            if owner_scores.get("Tester", float('inf')) <= self.ARM_LINK_ACCEPT_TH:
                best_owner = "Tester"
            else:
                return None

        # ============================================================
        # 🌟 新增（曖昧情況偏向施測者）：
        # Child 以「些微分差」贏過 Tester 時不予採信。
        # 施測者的手伸進兒童框、小朋友緊鄰在旁時，YOLO 對兒童
        # 手腕的估計常飄到施測者手附近，讓 Child 險勝幾幀 →
        # 假 Child 射線。要判給 Child，其連動分數必須比 Tester
        # 好至少 TESTER_PRIORITY_MARGIN；否則只要 Tester 連動
        # 可信（<= ARM_LINK_ACCEPT_TH）就判給 Tester。
        # 小朋友真的指物時分數通常 0.1~0.3、遠優於施測者，不受影響。
        # ============================================================
        if best_owner == "Child" and tester_present and child_present:
            _cs = owner_scores.get("Child", float('inf'))
            _ts = owner_scores.get("Tester", float('inf'))
            if _ts <= self.ARM_LINK_ACCEPT_TH and _cs > _ts - self.TESTER_PRIORITY_MARGIN:
                best_owner = "Tester"
        return best_owner

    def _child_crop_box(self, yolo_people, frame_w: int, frame_h: int):
        """🌟 新增（P6-7）：兒童手臂的裁切框。

        取兒童肩/肘/腕（5~10）中信心足夠的關鍵點，外接框再往外擴一個肩寬，
        裁到畫面範圍內。回傳 (x0, y0, x1, y1, 兒童手腕座標串列, 肩寬)；
        沒有兒童、或兩個手腕都不可信時回傳 None。
        肩寬量不到或太窄時以 CHILD_CROP_MIN_SHOULDER 代替。
        """
        child = next((p for p in (yolo_people or []) if p.get("owner") == "Child"), None)
        if child is None:
            return None
        k, c = np.asarray(child["kpts"], dtype=float), np.asarray(child["confs"], dtype=float)
        th = self.CHILD_CROP_KPT_CONF
        pts = np.array([k[i] for i in (5, 6, 7, 8, 9, 10) if c[i] >= th])
        wrists = [k[i] for i in (9, 10) if c[i] >= th]
        if len(pts) == 0 or not wrists:
            return None
        sh = float(np.linalg.norm(k[5] - k[6])) if (c[5] >= th and c[6] >= th) else 0.0
        sh = max(sh, self.CHILD_CROP_MIN_SHOULDER)
        x0, y0 = pts.min(0) - sh
        x1, y1 = pts.max(0) + sh
        x0, y0 = int(max(0, x0)), int(max(0, y0))
        x1, y1 = int(min(frame_w, x1)), int(min(frame_h, y1))
        return x0, y0, x1, y1, wrists, sh

    @staticmethod
    def _crop_landmarks_to_frame(crop_lms, box, frame_w: int, frame_h: int):
        """🌟 新增（P6-7）：裁切圖上的正規化關鍵點 → 整張畫面的正規化關鍵點。"""
        from types import SimpleNamespace
        x0, y0, x1, y1 = box
        cw, ch = float(x1 - x0), float(y1 - y0)
        return [SimpleNamespace(x=(x0 + lm.x * cw) / frame_w,
                                y=(y0 + lm.y * ch) / frame_h,
                                z=getattr(lm, "z", 0.0)) for lm in crop_lms]

    def _near_child_wrist(self, p_wri, child_wrists, shoulder: float) -> bool:
        """🌟 新增（P6-7）：手腕是否在兒童骨架手腕 CHILD_CROP_WRIST_MAX 肩寬內。"""
        lim = self.CHILD_CROP_WRIST_MAX * shoulder
        return any(math.hypot(p_wri[0] - w[0], p_wri[1] - w[1]) <= lim for w in child_wrists)

    def _detect_child_hands_crop(self, frame, yolo_people):
        """🌟 新增（P6-7）：裁兒童手臂區域、放大 CHILD_CROP_SCALE 倍後偵測手。

        回傳 [(整張畫面正規化的 21 點, 3D world landmarks 或 None), ...]。
        只保留手腕靠近兒童骨架手腕的手。偵測失敗時回傳空串列（不阻斷主流程）。
        """
        H, W = frame.shape[:2]
        box = self._child_crop_box(yolo_people, W, H)
        if box is None:
            return []
        x0, y0, x1, y1, wrists, sh = box
        if x1 - x0 < 20 or y1 - y0 < 20:
            return []
        big = cv2.resize(frame[y0:y1, x0:x1], None, fx=self.CHILD_CROP_SCALE, fy=self.CHILD_CROP_SCALE,
                         interpolation=cv2.INTER_CUBIC)
        try:
            res = self.mp_hands_crop.detect(
                mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(big, cv2.COLOR_BGR2RGB)))
        except Exception as e:
            print(f"⚠️ [InteractionEngine] 兒童裁切區手部偵測失敗：{e}")
            return []
        out = []
        world_all = getattr(res, "hand_world_landmarks", None) or []
        for hi, hl in enumerate(res.hand_landmarks or []):
            lms = self._crop_landmarks_to_frame(hl, (x0, y0, x1, y1), W, H)
            p_wri = (lms[self.WRIST].x * W, lms[self.WRIST].y * H)
            if not self._near_child_wrist(p_wri, wrists, sh):
                continue
            world = None
            if hi < len(world_all) and len(world_all[hi]) == 21:
                world = np.array([[q.x, q.y, q.z] for q in world_all[hi]], dtype=float)
            out.append((lms, world))
        return out

    def _mp_child_hand_gap(self, hands_px, child_idx) -> Optional[float]:
        """🌟 新增（P6-6）：兒童的手到其他 MediaPipe 手的最近指距（以兒童手掌長正規化）。

        hands_px：本幀所有 MediaPipe 手的 21 點像素座標。
        child_idx：其中歸給兒童、送進手勢判定的手的索引。
        量 21 點對 21 點的最近距離（不只手腕），手疊在一起、手指碰手指都量得到。
        只有一隻手、或沒有兒童的手時回傳 None（量不到，交給骨架判斷）。
        """
        n = len(hands_px)
        if n < 2:
            return None
        best = None
        for i in child_idx:
            if not (0 <= i < n):
                continue
            a = np.asarray(hands_px[i], dtype=float)
            palm = max(float(np.linalg.norm(a[self.WRIST] - a[self.MID_MCP])), 1.0)
            for k in range(n):
                if k == i:
                    continue
                b = np.asarray(hands_px[k], dtype=float)
                d = float(np.min(np.linalg.norm(a[:, None, :] - b[None, :, :], axis=2))) / palm
                best = d if best is None else min(best, d)
        return best

    def _decide_hands_too_close(self, yolo_close: bool, mp_gap: Optional[float]) -> bool:
        """🌟 新增（P6-6）：MediaPipe 量得到就以指距為準，量不到才用骨架手腕結果。"""
        if mp_gap is None:
            return bool(yolo_close)
        return bool(mp_gap < self.POINTING_HANDS_MP_GAP_MIN)

    def compute_hands_too_close(self, yolo_people) -> bool:
        """🌟 新增（P5-1）：兒童的手是否與另一隻手靠得太近。

        量「兒童任一手腕 → 最近的另一隻手腕」的距離，除以兒童肩寬。
        另一隻手腕包含：兒童自己的另一手、以及所有施測者的手。
        低於 POINTING_HANDS_APART_MIN 視為雙手靠在一起，不判定指向。

        關鍵點信心不足而量不到時回傳 False（放行）——
        無法量測不等於雙手靠近，擋下去只會製造漏偵。
        """
        L_SH, R_SH, L_WR, R_WR = 5, 6, 9, 10
        child, others = None, []
        for p in (yolo_people or []):
            kpts, confs = p.get("kpts"), p.get("confs")
            if kpts is None or confs is None:
                continue
            wrists = [kpts[j] for j in (L_WR, R_WR) if confs[j] >= 0.4]
            if p.get("owner") == "Child" and child is None:
                if confs[L_SH] >= 0.4 and confs[R_SH] >= 0.4:
                    shoulder = float(np.linalg.norm(kpts[L_SH] - kpts[R_SH]))
                    if shoulder > 1e-6:
                        child = (shoulder, wrists)
                # 兒童的肩寬量不到就無從正規化，整道檢查放行
            else:
                others.extend(wrists)
        if child is None:
            return False
        shoulder, child_wrists = child
        if not child_wrists:
            return False
        # 兒童自己的另一手也算「另一隻手」
        candidates = others + child_wrists
        for a in child_wrists:
            for b in candidates:
                d = float(np.linalg.norm(np.asarray(a, dtype=float) - np.asarray(b, dtype=float)))
                if d < 1e-6:
                    continue          # 同一個點，不是「另一隻手」
                if d / shoulder < self.POINTING_HANDS_APART_MIN:
                    return True
        return False

    def _aim_error_deg(self, origin, unit_vec, box) -> float:
        """🌟 新增（P3-1）：射線方向與「起點→框心」方向的夾角（度）。

        這是與距離無關的瞄準精度量測，用來取代 Ray-AABB 隱含的
        「瞄準誤差 <= 目標框角半徑」——後者手越靠近物品越寬鬆。
        """
        cx = (box[0] + box[2]) / 2.0
        cy = (box[1] + box[3]) / 2.0
        to_center = np.array([cx - origin[0], cy - origin[1]], dtype=float)
        return float(self.get_angle(unit_vec, to_center))
