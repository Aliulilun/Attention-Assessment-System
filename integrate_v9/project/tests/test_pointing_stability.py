# -*- coding: utf-8 -*-
"""P1-3 指向命中方向穩定性 / P1-4 例外快取歸零 的回歸測試。

這裡刻意不載入 YOLO / MediaPipe 模型：用 object.__new__ 造出一個
只帶必要屬性的 InteractionEngine，直接測 resolve_child_pointing_hit()
與 _is_ray_dir_stable() 的判定邏輯，讓測試在沒有 GPU / 沒有模型檔的
機器上也能跑，且結果完全確定（不依賴影片內容）。
"""
import math
import os
import sys
from collections import deque

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from modules.interaction import InteractionEngine


# ----------------------------------------------------------------------
# 輔助：造一個不載入任何模型的 InteractionEngine
# ----------------------------------------------------------------------
def make_engine(child_vectors, child_origins=None, dir_stable_deg=25.0,
                aim_max_deg=25.0, min_gap_scale=0.25, tip=None, scale=0.0):
    """child_vectors: [(dx, dy), ...] 依時間順序的射線向量。

    tip / scale 是 P3-1 接觸判定用的食指尖座標與手掌尺度。
    預設 scale=0 代表「量不到手掌尺度」，此時接觸判定只看框內與否。
    """
    eng = object.__new__(InteractionEngine)
    eng.POINTING_DIR_STABLE_DEG = dir_stable_deg
    eng.S8_DIR_STABLE_DEG = 25.0
    eng.POINTING_AIM_MAX_DEG = aim_max_deg
    eng.POINTING_MIN_GAP_SCALE = min_gap_scale
    eng.last_pointing_tip = {"Child": tip, "Tester": None}
    eng.last_pointing_scale = {"Child": scale, "Tester": 0.0}
    eng.POINTING_HANDS_APART_MIN = 0.8
    eng.last_hands_too_close = False
    if child_origins is None:
        child_origins = [(100, 500)] * len(child_vectors)
    eng.ray_history = {
        "Child": {
            "origin": deque([np.array(o, dtype=float) for o in child_origins], maxlen=5),
            "vector": deque([np.array(v, dtype=float) for v in child_vectors], maxlen=5),
        },
        "Tester": {"origin": deque(maxlen=5), "vector": deque(maxlen=5)},
    }
    return eng


def vec_at(deg, length=100.0):
    """以「螢幕座標」產生指定角度的向量（y 向下，與 atan2(v[1], v[0]) 一致）。"""
    r = math.radians(deg)
    return (length * math.cos(r), length * math.sin(r))


# 一個放在射線正前方（水平往右）的目標框
BOX_AHEAD = (600.0, 450.0, 800.0, 550.0)
MAX_T = 0.6 * math.hypot(1920, 1080)   # 與 analyze_interaction 內的算法一致


# ======================================================================
# _is_ray_dir_stable：新關卡的決策函式本身
# ======================================================================
class TestRayDirStable:

    def test_identical_vectors_are_stable(self):
        eng = make_engine([vec_at(0)] * 5)
        assert eng._is_ray_dir_stable("Child", max_deg=25.0) is True

    def test_single_vector_is_not_stable(self):
        """只有 1 筆歷史 = 剛開始指，資訊不足，不可判定為穩定。"""
        eng = make_engine([vec_at(0)])
        assert eng._is_ray_dir_stable("Child", max_deg=25.0) is False

    def test_empty_history_is_not_stable(self):
        eng = make_engine([])
        assert eng._is_ray_dir_stable("Child", max_deg=25.0) is False

    def test_small_wobble_still_stable(self):
        """真實的指向會有手抖；±8° 必須照樣通過，否則召回率會被這道關卡殺光。"""
        eng = make_engine([vec_at(d) for d in (-8, -4, 0, 4, 8)])
        assert eng._is_ray_dir_stable("Child", max_deg=25.0) is True

    def test_wide_sweep_is_not_stable(self):
        """手臂橫掃 ±40°：這正是 P1-3 要擋掉的動作。"""
        eng = make_engine([vec_at(d) for d in (-40, -20, 0, 20, 40)])
        assert eng._is_ray_dir_stable("Child", max_deg=25.0) is False

    def test_zero_length_vector_rejected(self):
        """含零向量時無法定義方向，必須保守回 False（不可除以 0）。"""
        eng = make_engine([vec_at(0), (0.0, 0.0), vec_at(0)])
        assert eng._is_ray_dir_stable("Child", max_deg=25.0) is False

    def test_threshold_is_respected(self):
        """同一組向量，門檻放寬就該通過——證明門檻真的有接上。"""
        vectors = [vec_at(d) for d in (-30, -15, 0, 15, 30)]
        assert make_engine(vectors)._is_ray_dir_stable("Child", max_deg=25.0) is False
        assert make_engine(vectors)._is_ray_dir_stable("Child", max_deg=45.0) is True


# ======================================================================
# resolve_child_pointing_hit：實際被 analyze_interaction 使用的命中判定
# ======================================================================
class TestResolveChildPointingHit:

    def test_stable_ray_at_box_hits(self):
        """穩定指向目標框 → 命中，且回傳命中的是哪個框。"""
        eng = make_engine([vec_at(d) for d in (-3, -1, 0, 1, 3)])
        hit, box, origin, unit = eng.resolve_child_pointing_hit({"Child"}, [BOX_AHEAD], MAX_T)
        assert hit is True
        assert box == BOX_AHEAD
        assert origin == (100, 500)
        assert unit is not None

    def test_sweeping_ray_over_box_does_not_hit(self):
        """🌟 P1-3 核心回歸：掃動的射線平均後仍會落在框上，但不該算命中。

        ±40° 掃動下，_robust_average_vector 會留下中位數附近那群
        （-20/0/20）再平均，方向仍然對著 BOX_AHEAD——修正前這裡回 True。
        修正後由 _is_ray_dir_stable 擋下。
        """
        vectors = [vec_at(d) for d in (-40, -20, 0, 20, 40)]
        eng = make_engine(vectors)

        # 先確認「平均後的射線確實打中框」，否則這個測試證明不了任何事
        avg = eng._robust_average_vector([np.array(v, dtype=float) for v in vectors])
        unit = avg / np.linalg.norm(avg)
        assert eng.ray_intersects_box((100, 500), unit, BOX_AHEAD, max_t=MAX_T) is True

        # 有了上面那行，下面這行才有意義：擋掉它的是方向穩定性，不是幾何
        hit, box, _, _ = eng.resolve_child_pointing_hit({"Child"}, [BOX_AHEAD], MAX_T)
        assert hit is False
        assert box is None

    def test_dwell_not_reached_no_hit(self):
        """dwell 未達門檻時 Child 不在 pointing_owners，直接不算命中。"""
        eng = make_engine([vec_at(0)] * 5)
        hit, box, origin, unit = eng.resolve_child_pointing_hit(set(), [BOX_AHEAD], MAX_T)
        assert (hit, box, origin, unit) == (False, None, None, None)

    def test_empty_ray_history_no_hit(self):
        eng = make_engine([])
        hit, box, origin, unit = eng.resolve_child_pointing_hit({"Child"}, [BOX_AHEAD], MAX_T)
        assert (hit, box, origin, unit) == (False, None, None, None)

    def test_stable_ray_missing_box(self):
        """穩定但沒指到任何框：不算命中，但射線本身成立（origin/unit 有值）。"""
        eng = make_engine([vec_at(d) for d in (-3, -1, 0, 1, 3)])
        far_box = (600.0, 50.0, 800.0, 150.0)   # 在射線上方，射不到
        hit, box, origin, unit = eng.resolve_child_pointing_hit({"Child"}, [far_box], MAX_T)
        assert hit is False
        assert box is None
        assert origin == (100, 500)
        assert unit is not None

    def test_no_boxes_no_hit(self):
        eng = make_engine([vec_at(d) for d in (-3, -1, 0, 1, 3)])
        hit, box, _, _ = eng.resolve_child_pointing_hit({"Child"}, [], MAX_T)
        assert hit is False
        assert box is None

    def test_max_ray_t_still_enforced(self):
        """P0-3 的射線長度上限不可因為這次重構而失效。"""
        eng = make_engine([vec_at(d) for d in (-3, -1, 0, 1, 3)])
        assert eng.resolve_child_pointing_hit({"Child"}, [BOX_AHEAD], MAX_T)[0] is True
        # 把上限縮到框之前（框左緣距起點 500px）
        assert eng.resolve_child_pointing_hit({"Child"}, [BOX_AHEAD], 100.0)[0] is False

    def test_first_matching_box_is_returned(self):
        """多個框同時在射線上時，回傳最先命中的那個（與原本 break 行為一致）。"""
        eng = make_engine([vec_at(d) for d in (-3, -1, 0, 1, 3)])
        near = (300.0, 450.0, 400.0, 550.0)
        hit, box, _, _ = eng.resolve_child_pointing_hit({"Child"}, [near, BOX_AHEAD], MAX_T)
        assert hit is True
        assert box == near


# ======================================================================
# 召回率把關：新門檻不可把「真的有指」變成永遠測不到
# ======================================================================
class TestRecallNotDestroyed:

    def test_arm_raise_then_hold_eventually_hits(self):
        """真實指向 = 先把手舉過去（方向大幅變動），再停住。

        ray_history 是 maxlen=5 的 deque，舉手那幾幀一開始會留在歷史裡
        讓方向判定為不穩定；重點是它們會被滾出去，指向停住後必須命中。
        若這裡永遠測不到，代表門檻訂得太嚴、召回率會歸零。
        """
        # 前 3 幀：手臂往目標揮過去；之後 7 幀：停在目標上（±2° 手抖）
        seq = [vec_at(60), vec_at(40), vec_at(20)] + \
              [vec_at(d) for d in (2, -2, 1, -1, 0, 1, -1)]

        eng = make_engine([])
        hits = []
        for i, v in enumerate(seq):
            eng.ray_history["Child"]["vector"].append(np.array(v, dtype=float))
            eng.ray_history["Child"]["origin"].append(np.array((100, 500), dtype=float))
            owners = {"Child"} if i + 1 >= 3 else set()      # dwell >= DWELL_FRAMES(3)
            hits.append(eng.resolve_child_pointing_hit(owners, [BOX_AHEAD], MAX_T)[0])

        assert any(hits), "手停住之後仍測不到指向 → 門檻過嚴，召回率會歸零"
        assert hits[-1] is True, "指向已穩定持續，最後一幀必須命中"
        # 舉手過程中（歷史裡還混著大角度）不應該就先報命中
        assert hits[2] is False, "舉手途中方向還在大幅變動，不該算命中"

    def test_allowed_total_spread_is_about_50_deg(self):
        """門檻是「各幀與均值夾角 < 25°」，等於總擺幅約 50° 以內都放行。

        這條把門檻的實際鬆緊度釘在測試裡：日後有人調 POINTING_DIR_STABLE_DEG
        時，能立刻看出對真實手抖的容忍範圍變成多少。
        """
        # 總擺幅 40°（±20）→ 通過
        assert make_engine([vec_at(d) for d in (-20, -10, 0, 10, 20)]) \
            ._is_ray_dir_stable("Child", max_deg=25.0) is True
        # 總擺幅 60°（±30）→ 擋下
        assert make_engine([vec_at(d) for d in (-30, -15, 0, 15, 30)]) \
            ._is_ray_dir_stable("Child", max_deg=25.0) is False


# ======================================================================
# Stage 8 的既有行為不可被 P1-3 動到
# ======================================================================
class TestStage8Untouched:

    def test_s8_threshold_still_separate(self):
        """POINTING_DIR_STABLE_DEG 與 S8_DIR_STABLE_DEG 必須是兩個獨立旋鈕。"""
        eng = make_engine([vec_at(0)] * 3, dir_stable_deg=45.0)
        assert eng.POINTING_DIR_STABLE_DEG == 45.0
        assert eng.S8_DIR_STABLE_DEG == 25.0


# ======================================================================
# P1-4：analyze_interaction 拋例外時，快取不可沿用上一幀的 True
# ======================================================================
class TestPointingCacheOnException:

    def test_batch_entry_resets_cache_on_exception(self):
        """hurry/main.py 例外分支必須把 last_child_is_pointing_hit 歸零。

        用原始碼檢查而非執行整個主迴圈：主迴圈需要影片、模型與 GPU，
        無法在單元測試中重現；而這個修正的重點就是「例外分支裡有沒有
        那一行歸零」，靜態檢查足以守住它不被改回去。
        """
        path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                            "hurry", "main.py")
        with open(path, encoding="utf-8") as f:
            lines = f.readlines()

        # 找到 analyze_interaction 的那個 except 區塊
        idx = None
        for i, line in enumerate(lines):
            if "interaction.analyze_interaction(" in line:
                idx = i
                break
        assert idx is not None, "找不到 analyze_interaction 呼叫點"

        block = "".join(lines[idx:idx + 15])
        assert "except" in block, "analyze_interaction 應包在 try/except 內"
        assert "last_child_is_pointing_hit = False" in block, (
            "例外分支未將 last_child_is_pointing_hit 歸零："
            "卡在 True 會讓上升邊緣永遠不再觸發，後續指向全部漏記"
        )


class TestContactVeto:
    """P3-1：有接觸或抓取就不算指向。"""

    def test_origin_inside_box_is_not_a_hit(self):
        """射線起點落在框內 → 不命中。

        這是原本 Ray-AABB 的退化情形：tmin < 0 被 max(0, tmin) 夾成 0，
        tmax >= 0 恆成立，方向完全不參與運算。實測 52 號影片 Stage 7 的
        4 個命中幀全部如此，食指其實指向物品的反方向（夾角 142°）。
        """
        inside = (700.0, 500.0)   # BOX_AHEAD 的正中心
        # 方向朝左（遠離框），舊版仍會回報命中
        eng = make_engine([vec_at(180)] * 5, child_origins=[inside] * 5)
        assert eng.ray_intersects_box(inside, np.array([-1.0, 0.0]), BOX_AHEAD,
                                      max_t=MAX_T) is False
        assert eng.resolve_child_pointing_hit({"Child"}, [BOX_AHEAD], MAX_T)[0] is False

    def test_origin_inside_box_legacy_behaviour_still_available(self):
        """關掉 reject_origin_inside 時維持原本的純 AABB 語意（供其他幾何用途）。"""
        eng = make_engine([vec_at(0)] * 5)
        assert eng.ray_intersects_box((700.0, 500.0), np.array([-1.0, 0.0]), BOX_AHEAD,
                                      max_t=MAX_T, reject_origin_inside=False) is True

    def test_fingertip_inside_box_is_not_a_hit(self):
        """食指尖伸進框內（抓著東西）→ 不命中，即使射線方向完美。"""
        eng = make_engine([vec_at(0)] * 5, tip=(700, 500), scale=40.0)
        assert eng.resolve_child_pointing_hit({"Child"}, [BOX_AHEAD], MAX_T)[0] is False

    def test_fingertip_too_close_is_not_a_hit(self):
        """指尖離框只有 0.1 倍手掌尺度（碰到了）→ 不命中。"""
        eng = make_engine([vec_at(0)] * 5, tip=(596, 500), scale=40.0)  # 間隙 4px = 0.1 scale
        assert eng.resolve_child_pointing_hit({"Child"}, [BOX_AHEAD], MAX_T)[0] is False

    def test_fingertip_far_enough_still_hits(self):
        """指尖離框 1 倍手掌尺度以上 → 正常命中，沒有誤殺。"""
        eng = make_engine([vec_at(0)] * 5, tip=(560, 500), scale=40.0)  # 間隙 40px = 1.0 scale
        assert eng.resolve_child_pointing_hit({"Child"}, [BOX_AHEAD], MAX_T)[0] is True

    def test_missing_scale_does_not_block(self):
        """量不到手掌尺度時只做框內判定，不因為無法量測就否決（避免製造漏偵）。"""
        eng = make_engine([vec_at(0)] * 5, tip=(596, 500), scale=0.0)
        assert eng.resolve_child_pointing_hit({"Child"}, [BOX_AHEAD], MAX_T)[0] is True


class TestAimGate:
    """P3-1：瞄準誤差閘——與手離物品的距離無關。"""

    def test_well_aimed_hits(self):
        eng = make_engine([vec_at(0)] * 5)
        assert eng.resolve_child_pointing_hit({"Child"}, [BOX_AHEAD], MAX_T)[0] is True

    def test_wide_aim_rejected_even_if_ray_grazes_box(self):
        """射線擦過框邊但瞄準誤差超標 → 不算命中。

        近距離的大框角半徑可以到 60° 以上，Ray-AABB 會放行；
        瞄準閘與距離無關，把這種「站很近所以怎麼指都算中」擋掉。
        """
        big_box = (150.0, 400.0, 900.0, 900.0)   # 從 (100,500) 看過去角半徑很大
        origin = (100.0, 500.0)
        eng = make_engine([vec_at(50)] * 5, child_origins=[origin] * 5)
        # Ray-AABB 本身是命中的
        unit = np.array(vec_at(50)) / np.linalg.norm(vec_at(50))
        assert eng.ray_intersects_box(origin, unit, big_box, max_t=MAX_T) is True
        # 但瞄準誤差超過門檻
        assert eng._aim_error_deg(origin, unit, big_box) > eng.POINTING_AIM_MAX_DEG
        assert eng.resolve_child_pointing_hit({"Child"}, [big_box], MAX_T)[0] is False

    def test_aim_error_is_symmetric_and_zero_on_center(self):
        eng = make_engine([vec_at(0)] * 5)
        origin = (100.0, 500.0)
        # 容差 0.01°：get_angle 正規化時加了 1e-9 的 epsilon，
        # 在 arccos(1-1e-9) 附近會被放大成約 0.0026°，屬預期的數值誤差。
        assert eng._aim_error_deg(origin, np.array([1.0, 0.0]), BOX_AHEAD) == pytest.approx(0.0, abs=0.01)
        a_up = eng._aim_error_deg(origin, np.array(vec_at(-10)), BOX_AHEAD)
        a_dn = eng._aim_error_deg(origin, np.array(vec_at(10)), BOX_AHEAD)
        assert a_up == pytest.approx(a_dn, abs=1e-6)


class TestPointingEventMerge:
    """P3-2：一次持續的指向只算一次，訊號抖動不重複計次。"""

    @staticmethod
    def _run(signal_frames, fps=30.0):
        """signal_frames: [bool, ...] 逐幀的 child_is_pointing_hit。回傳計次結果。"""
        from modules.scoring_engine import POINTING_COOLDOWN_SEC, POINTING_GAP_SEC
        rec = {"_prev_pointing": False, "_last_pointing_time": -999.0,
               "_last_pointing_active_time": -999.0, "count": 0}
        for i, hit in enumerate(signal_frames):
            t = i / fps
            resumed = (t - rec["_last_pointing_active_time"]) < POINTING_GAP_SEC
            if hit and not rec["_prev_pointing"] and not resumed:
                if t - rec["_last_pointing_time"] > POINTING_COOLDOWN_SEC:
                    rec["count"] += 1
                    rec["_last_pointing_time"] = t
            if hit:
                rec["_last_pointing_active_time"] = t
            rec["_prev_pointing"] = hit
        return rec["count"]

    def test_continuous_pointing_counts_once(self):
        """連續 16 秒的指向 = 1 次（原本會被 0.8 秒冷卻切成十幾次）。"""
        assert self._run([True] * int(16 * 30)) == 1

    def test_flickering_signal_counts_once(self):
        """每秒閃斷 0.5 秒的 16 秒指向仍是 1 次——中斷沒超過 POINTING_GAP_SEC。"""
        sig = []
        for _ in range(16):
            sig += [True] * 15 + [False] * 15   # 0.5s 有、0.5s 無
        assert self._run(sig) == 1

    def test_genuinely_separate_pointings_count_separately(self):
        """兩次指向中間空了 4 秒 → 正常計 2 次，合併機制沒有吃掉真實事件。"""
        sig = [True] * 60 + [False] * 120 + [True] * 60
        assert self._run(sig) == 2

    def test_gap_just_below_threshold_merges(self):
        """空檔略短於門檻 → 合併為 1 次。"""
        from modules.scoring_engine import POINTING_GAP_SEC
        gap = int((POINTING_GAP_SEC - 0.2) * 30)
        assert self._run([True] * 60 + [False] * gap + [True] * 60) == 1

    def test_gap_just_above_threshold_splits(self):
        """空檔略長於門檻 → 分成 2 次。"""
        from modules.scoring_engine import POINTING_GAP_SEC
        gap = int((POINTING_GAP_SEC + 0.2) * 30)
        assert self._run([True] * 60 + [False] * gap + [True] * 60) == 2


class TestHandsTooCloseVeto:
    """P5-1：雙手靠在一起就不判定指向。"""

    @staticmethod
    def _person(owner, shoulder_w=100.0, wrists=((0.0, 0.0),), conf=0.9):
        """造一個 yolo_people 項目：只填 compute_hands_too_close 會讀的欄位。"""
        kpts = np.zeros((17, 2), dtype=float)
        confs = np.zeros(17, dtype=float)
        kpts[5] = (0.0, 0.0)            # 左肩
        kpts[6] = (shoulder_w, 0.0)     # 右肩
        confs[5] = confs[6] = 0.9
        for idx, w in zip((9, 10), wrists):   # 左腕、右腕
            kpts[idx] = w
            confs[idx] = conf
        return {"owner": owner, "kpts": kpts, "confs": confs}

    def test_child_hands_apart_is_allowed(self):
        """雙手分開（1.5 倍肩寬）→ 不否決。"""
        eng = make_engine([vec_at(0)] * 5)
        ppl = [self._person("Child", 100.0, ((0.0, 200.0), (150.0, 200.0)))]
        assert eng.compute_hands_too_close(ppl) is False

    def test_child_hands_close_is_vetoed(self):
        """雙手靠在一起（0.3 倍肩寬）→ 否決。"""
        eng = make_engine([vec_at(0)] * 5)
        ppl = [self._person("Child", 100.0, ((0.0, 200.0), (30.0, 200.0)))]
        assert eng.compute_hands_too_close(ppl) is True

    def test_tester_hand_near_child_hand_is_vetoed(self):
        """施測者的手靠近兒童的手 → 否決（這是使用者指出的第二種情境）。"""
        eng = make_engine([vec_at(0)] * 5)
        ppl = [self._person("Child", 100.0, ((0.0, 200.0), (500.0, 200.0))),
               self._person("Tester", 300.0, ((20.0, 200.0), (900.0, 900.0)))]
        assert eng.compute_hands_too_close(ppl) is True

    def test_low_confidence_wrist_fails_open(self):
        """關鍵點信心不足 → 放行，不製造漏偵。"""
        eng = make_engine([vec_at(0)] * 5)
        ppl = [self._person("Child", 100.0, ((0.0, 200.0), (30.0, 200.0)), conf=0.2)]
        assert eng.compute_hands_too_close(ppl) is False

    def test_missing_shoulder_fails_open(self):
        """量不到肩寬就無從正規化 → 放行。"""
        eng = make_engine([vec_at(0)] * 5)
        p = self._person("Child", 100.0, ((0.0, 200.0), (30.0, 200.0)))
        p["confs"][5] = 0.1
        assert eng.compute_hands_too_close([p]) is False

    def test_no_people_fails_open(self):
        eng = make_engine([vec_at(0)] * 5)
        assert eng.compute_hands_too_close([]) is False
        assert eng.compute_hands_too_close(None) is False

    def test_veto_blocks_resolve(self):
        """旗標為真時，命中判定直接回傳未命中——即使射線完美瞄準。"""
        eng = make_engine([vec_at(0)] * 5)
        assert eng.resolve_child_pointing_hit({"Child"}, [BOX_AHEAD], MAX_T)[0] is True
        eng.last_hands_too_close = True
        assert eng.resolve_child_pointing_hit({"Child"}, [BOX_AHEAD], MAX_T)[0] is False

    def test_threshold_is_configurable(self):
        """門檻是具名參數，調整後行為跟著變。"""
        eng = make_engine([vec_at(0)] * 5)
        ppl = [self._person("Child", 100.0, ((0.0, 200.0), (60.0, 200.0)))]  # 0.6 倍肩寬
        eng.POINTING_HANDS_APART_MIN = 0.8
        assert eng.compute_hands_too_close(ppl) is True
        eng.POINTING_HANDS_APART_MIN = 0.5
        assert eng.compute_hands_too_close(ppl) is False


# ======================================================================
# P5-2：Stage 8 嚴格旗標也要套用「雙手靠在一起」否決
# 原本 P5-1 只接在 resolve_child_pointing_hit（Stage 1-7、9-10），
# Stage 8 走 last_child_pointing_stable，沒有這道否決。
# 2026-12-16 逐格量測：78-S8、103-S8 的誤報當下 last_hands_too_close 皆為 True。
# ======================================================================
class TestStage8HandsTooClose:

    def _s8_engine(self):
        eng = make_engine([vec_at(0)] * 5)
        eng.S8_MIN_DWELL_FRAMES = 10
        eng.frame_stride = 1
        eng.dwell_counters = {"Child": 12, "Tester": 0}
        return eng

    def test_stable_pointing_passes(self):
        eng = self._s8_engine()
        assert eng._compute_child_pointing_stable(True) is True

    def test_hands_too_close_vetoes_stage8(self):
        eng = self._s8_engine()
        eng.last_hands_too_close = True
        assert eng._compute_child_pointing_stable(True) is False

    def test_no_ray_is_not_stable(self):
        eng = self._s8_engine()
        assert eng._compute_child_pointing_stable(False) is False

    def test_short_dwell_is_not_stable(self):
        eng = self._s8_engine()
        eng.dwell_counters["Child"] = 9
        assert eng._compute_child_pointing_stable(True) is False

    def test_unstable_direction_is_not_stable(self):
        eng = make_engine([vec_at(-40), vec_at(40), vec_at(-40), vec_at(40), vec_at(0)])
        eng.S8_MIN_DWELL_FRAMES = 10
        eng.frame_stride = 1
        eng.dwell_counters = {"Child": 12, "Tester": 0}
        assert eng._compute_child_pointing_stable(True) is False


# ======================================================================
# P6-3：兒童的 align（手腕→食指根 vs 食指根→指尖）改用 MediaPipe 3D world landmarks
# 2D 畫面在手側轉、斜放時會把這個夾角算歪。2026-12-16 離線重播（49 格＋26 段）：
# 門檻維持 55°、只換成 3D，誤報格 6 -> 1，真指向不變。
# 取不到 3D 座標時退回 2D（行為與原本相同）。
# ======================================================================
from types import SimpleNamespace
from modules.interaction import LegacyHandLms

# 像素座標（1000x1000 畫面）。手腕偏右下 → 2D align 約 63°，其餘手勢條件全部成立。
_HAND_2D = {
    0: (620, 760),                                   # 手腕
    4: (480, 710),                                   # 拇指尖（貼近食指根）
    5: (470, 700), 6: (465, 640), 8: (460, 580),     # 食指 MCP / PIP / TIP（伸直）
    9: (500, 700), 10: (505, 670), 12: (505, 720),   # 中指（彎）
    13: (525, 705), 14: (530, 675), 16: (530, 725),  # 無名指（彎）
    17: (548, 715), 18: (553, 690), 20: (550, 730),  # 小指（彎）
}


def _hand_lms():
    pts = []
    for i in range(21):
        x, y = _HAND_2D.get(i, _HAND_2D[0])
        pts.append(SimpleNamespace(x=x / 1000.0, y=y / 1000.0, z=0.0))
    return LegacyHandLms(pts)


def _world(aligned: bool):
    w = np.zeros((21, 3), dtype=float)
    if aligned:
        w[5] = (0.0, -0.05, 0.0)
        w[8] = (0.0, -0.12, 0.0)    # 手腕→食指根→指尖 同一直線
    else:
        w[5] = (0.05, 0.0, 0.0)
        w[8] = (0.05, -0.07, 0.0)   # 90°
    return w


def _gate_engine():
    eng = object.__new__(InteractionEngine)
    eng.ARM_FINGER_MAX_ANGLE = 45.0
    return eng


class TestAlign3D:

    def test_2d_only_rejects_bent_wrist(self):
        """前提：這隻合成手在 2D 下只卡 align。"""
        eng = _gate_engine()
        assert eng.is_valid_pointing(_hand_lms(), 1000, 1000, "Child") is None
        assert eng.last_reject_reason == "align"

    def test_world_aligned_passes(self):
        eng = _gate_engine()
        assert eng.is_valid_pointing(_hand_lms(), 1000, 1000, "Child", world=_world(True)) is not None

    def test_world_misaligned_rejects(self):
        eng = _gate_engine()
        assert eng.is_valid_pointing(_hand_lms(), 1000, 1000, "Child", world=_world(False)) is None
        assert eng.last_reject_reason == "align"

    def test_world_none_falls_back_to_2d(self):
        eng = _gate_engine()
        assert eng.is_valid_pointing(_hand_lms(), 1000, 1000, "Child", world=None) is None
        assert eng.last_reject_reason == "align"

    def test_tester_branch_unchanged(self):
        """施測者的 t-align 不受 3D 影響（只改兒童）。"""
        eng = _gate_engine()
        assert eng.is_valid_pointing(_hand_lms(), 1000, 1000, "Tester", world=_world(True)) is None

    def test_align_angle_helper(self):
        eng = _gate_engine()
        P = {k: np.array(v, dtype=float) for k, v in _HAND_2D.items()}
        a2 = eng._child_align_deg(P[0], P[5], P[8], None)
        assert 60 < a2 < 66
        assert eng._child_align_deg(P[0], P[5], P[8], _world(True)) < 1
        assert 89 < eng._child_align_deg(P[0], P[5], P[8], _world(False)) < 91


# ======================================================================
# P6-6：雙手靠近改用 MediaPipe 手部 21 點量「兒童的手 → 其他手」最近指距
# YOLO-Pose 手腕關鍵點在雙手交疊時會亂跳（102-S4：比值逐幀 0.08~0.85），
# 剛好在 0.8 門檻上下時又一閃一閃（103-S8）。MediaPipe 指距平順。
# 2026-12-17 開發組 75 項重播：門檻 0.4~1.0 掌長結果相同
#   （真指向 2/15、誤報 0）；骨架版 1/15＋誤報 1，或加維持 1/15＋誤報 0。
# MediaPipe 只看到一隻手（兩手重疊常被當成一隻）時退回骨架手腕判斷。
# ======================================================================
def _hand_px(x0, y0, s=50.0):
    """以 (x0, y0) 為手腕、掌長 s 的假手（21 點），手指朝上排開"""
    P = np.zeros((21, 2), dtype=float)
    P[:, 0] = x0
    P[:, 1] = y0 - np.linspace(0, 2 * s, 21)
    P[9] = (x0, y0 - s)       # MID_MCP：掌長 = s
    return P


class TestMpHandGap:

    def _eng(self):
        eng = make_engine([vec_at(0)] * 5)
        eng.POINTING_HANDS_MP_GAP_MIN = 0.6
        return eng

    def test_single_hand_is_unmeasurable(self):
        assert self._eng()._mp_child_hand_gap([_hand_px(100, 300)], [0]) is None

    def test_no_child_hand_is_unmeasurable(self):
        hands = [_hand_px(100, 300), _hand_px(400, 300)]
        assert self._eng()._mp_child_hand_gap(hands, []) is None

    def test_gap_normalised_by_child_palm(self):
        hands = [_hand_px(100, 300), _hand_px(200, 300)]   # 橫向相隔 100px、掌長 50
        assert abs(self._eng()._mp_child_hand_gap(hands, [0]) - 2.0) < 1e-6

    def test_min_over_child_hands(self):
        hands = [_hand_px(100, 300), _hand_px(130, 300), _hand_px(500, 300)]
        g = self._eng()._mp_child_hand_gap(hands, [2, 0])
        assert abs(g - 0.6) < 1e-6          # 0 號與 1 號相隔 30px / 50

    def test_bad_index_ignored(self):
        hands = [_hand_px(100, 300), _hand_px(200, 300)]
        assert self._eng()._mp_child_hand_gap(hands, [5]) is None


class TestHandsCloseDecision:

    def _eng(self):
        eng = make_engine([vec_at(0)] * 5)
        eng.POINTING_HANDS_MP_GAP_MIN = 0.6
        return eng

    def test_mp_close_overrides_yolo_apart(self):
        # 103-S8 型：骨架手腕剛好量到 0.81（放行），MediaPipe 指距 0.2 → 擋
        assert self._eng()._decide_hands_too_close(False, 0.2) is True

    def test_mp_apart_overrides_yolo_close(self):
        # 102-S4 型：骨架手腕亂跳量到 0.3（擋），MediaPipe 指距 0.64 → 放行
        assert self._eng()._decide_hands_too_close(True, 0.64) is False

    def test_fallback_to_yolo_when_unmeasurable(self):
        eng = self._eng()
        assert eng._decide_hands_too_close(True, None) is True
        assert eng._decide_hands_too_close(False, None) is False

    def test_threshold_is_strict_less_than(self):
        assert self._eng()._decide_hands_too_close(False, 0.6) is False


# ======================================================================
# P6-5：推論與繪圖分離
# analyze_interaction 原本把分隔線、目標框、人體框、手指關節圓點
# 直接畫在要推論的畫面上（而且畫在推論之前），YOLO-Pose / MediaPipe /
# 膚色檢查看到的都是被框線覆蓋過的畫面。現在推論只吃乾淨 frame，
# 繪圖畫在 draw_frame（沒給時畫在傳入的 frame，推論改用內部複本）。
# ======================================================================
class _SpyPose:
    def __init__(self):
        self.seen = []

    def track(self, img, **kw):
        self.seen.append(img.copy())
        return []          # 沒有人 -> analyze_interaction 提前返回


def _ia_engine():
    eng = make_engine([vec_at(0)] * 5)
    eng.divider_ratio = 0.5
    eng.C_TESTER, eng.C_CHILD = (255, 0, 0), (0, 0, 255)
    eng.hand_owner_tracks = []
    eng.HAND_TRACK_MAX_AGE = 10
    eng.frame_stride = 1
    eng.model_human = _SpyPose()
    return eng


class TestInferenceUsesCleanFrame:

    BOXES = [(100.0, 100.0, 200.0, 200.0)]

    def test_draw_frame_given_frame_untouched_and_pose_sees_clean(self):
        eng = _ia_engine()
        frame = np.full((480, 640, 3), 90, dtype=np.uint8)
        clean = frame.copy()
        canvas = frame.copy()
        eng.analyze_interaction(frame, self.BOXES, draw_frame=canvas)
        assert np.array_equal(frame, clean), "推論用的 frame 被畫上東西了"
        assert np.array_equal(eng.model_human.seen[0], clean), "YOLO-Pose 看到的不是乾淨畫面"
        assert not np.array_equal(canvas, clean), "繪圖沒有畫到 draw_frame 上"

    def test_no_draw_frame_keeps_old_contract_but_infers_clean(self):
        eng = _ia_engine()
        frame = np.full((480, 640, 3), 90, dtype=np.uint8)
        clean = frame.copy()
        eng.analyze_interaction(frame, self.BOXES)
        assert np.array_equal(eng.model_human.seen[0], clean), "YOLO-Pose 看到的不是乾淨畫面"
        assert not np.array_equal(frame, clean), "舊呼叫方式應照舊畫在傳入的 frame 上"

    def test_size_mismatch_rejected(self):
        eng = _ia_engine()
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        with pytest.raises(ValueError):
            eng.analyze_interaction(frame, [], draw_frame=np.zeros((240, 320, 3), dtype=np.uint8))


# ======================================================================
# P6-7：兒童的手改由「裁兒童手臂區域、放大 2 倍」另外偵測
# 整張 1920x1080 畫面上兒童的手太小，MediaPipe 多半只抓到施測者的手
# （93-S3 取樣 26 幀只 5 幀偵測到兒童手；裁切後 22 幀）。
# 2026-12-18 開發組 75 項重播：真指向 2/15 -> 4/15（+93-S3、51-S8），誤報 0。
# ======================================================================
def _person(owner, kpts, conf=0.9):
    k = np.zeros((17, 2), dtype=np.float32)
    c = np.zeros(17, dtype=np.float32)
    for i, (x, y) in kpts.items():
        k[i] = (x, y)
        c[i] = conf
    return {"owner": owner, "kpts": k, "confs": c, "box": np.array([0, 0, 1, 1]), "scale": 1.0}


def _child_arm(x=1400.0, y=500.0, sh=100.0, conf=0.9):
    # 肩 5/6、肘 7/8、腕 9/10
    return _person("Child", {5: (x, y), 6: (x + sh, y), 7: (x, y + 80), 8: (x + sh, y + 80),
                             9: (x - 20, y + 160), 10: (x + sh + 20, y + 160)}, conf)


class TestChildCropBox:

    def _eng(self):
        eng = make_engine([vec_at(0)] * 5)
        eng.CHILD_CROP_KPT_CONF = 0.3
        eng.CHILD_CROP_MIN_SHOULDER = 60.0
        return eng

    def test_box_covers_arm_plus_one_shoulder_margin(self):
        box = self._eng()._child_crop_box([_child_arm()], 1920, 1080)
        x0, y0, x1, y1, wrists, sh = box
        assert abs(sh - 100.0) < 1e-6
        assert (x0, y0, x1, y1) == (1280, 400, 1620, 760)
        assert len(wrists) == 2

    def test_box_clipped_to_frame(self):
        x0, y0, x1, y1, _, _ = self._eng()._child_crop_box([_child_arm(x=1850, y=10)], 1920, 1080)
        assert x0 >= 0 and y0 == 0 and x1 == 1920 and y1 <= 1080

    def test_no_child_returns_none(self):
        tester = _person("Tester", {5: (100, 100), 6: (200, 100), 9: (100, 300), 10: (200, 300)})
        assert self._eng()._child_crop_box([tester], 1920, 1080) is None

    def test_no_confident_wrist_returns_none(self):
        assert self._eng()._child_crop_box([_child_arm(conf=0.2)], 1920, 1080) is None

    def test_narrow_shoulder_uses_minimum_margin(self):
        *_, sh = self._eng()._child_crop_box([_child_arm(sh=20.0)], 1920, 1080)
        assert sh == 60.0


class TestCropLandmarkMapping:

    def test_maps_back_to_full_frame_normalised(self):
        eng = make_engine([vec_at(0)] * 5)
        crop_lms = [SimpleNamespace(x=0.5, y=0.25, z=0.1)] * 21
        out = eng._crop_landmarks_to_frame(crop_lms, (100, 200, 300, 600), 1000, 800)
        # 裁切框寬 200、高 400：(0.5, 0.25) -> 像素 (200, 300) -> 正規化 (0.2, 0.375)
        assert abs(out[0].x - 0.2) < 1e-9 and abs(out[0].y - 0.375) < 1e-9
        assert len(out) == 21


class TestChildWristGate:

    def test_hand_far_from_child_wrist_is_rejected(self):
        eng = make_engine([vec_at(0)] * 5)
        eng.CHILD_CROP_WRIST_MAX = 0.7
        wrists = [np.array([1000.0, 500.0])]
        assert eng._near_child_wrist((1060, 500), wrists, 100.0) is True
        assert eng._near_child_wrist((1080, 500), wrists, 100.0) is False



def _armed(owner, wrist, sh=100.0, conf=0.9):
    """肩寬 sh、兩個手腕都在 wrist 的人（arm link 走「手腕距離 / 肩寬」那條路）。"""
    x, y = wrist
    p = _person(owner, {5: (x - sh / 2, y - 200), 6: (x + sh / 2, y - 200),
                        9: (x, y), 10: (x, y)}, conf)
    p["scale"] = sh
    return p


class TestCropHandOwner:
    """P6-8：裁切偵測到的手也要過全畫面那套歸屬規則（測試組 64-S4：施測者的手伸到兒童面前）。"""

    def _eng(self):
        return make_engine([vec_at(0)] * 5)

    def test_tester_hand_near_child_wrist_goes_to_tester(self):
        # 手腕在兒童區（DIVIDER 960 右側），離施測者手腕 0.1 肩寬、離兒童手腕 0.4 肩寬
        people = [_armed("Tester", (1050.0, 600.0)), _armed("Child", (1100.0, 600.0))]
        assert self._eng()._raw_hand_owner((1060, 600), people, 960, True, True) == "Tester"

    def test_child_hand_stays_child(self):
        people = [_armed("Tester", (500.0, 600.0)), _armed("Child", (1400.0, 600.0))]
        assert self._eng()._raw_hand_owner((1405, 600), people, 960, True, True) == "Child"

    def test_crop_loop_checks_owner_before_evaluating(self):
        src = open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "modules", "interaction.py"), encoding="utf-8").read()
        i = src.index("for _lms, _world in self._detect_child_hands_crop(frame, yolo_people):")
        seg = src[i:src.index("self._evaluate_hand(", i)]
        assert "_raw_hand_owner(" in seg and '!= "Child"' in seg

if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
