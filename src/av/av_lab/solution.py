"""Day 23 · AV · các hàm bạn viết (TODO 1-7, bonus ORU).

``tracker.py`` (given) gọi các hàm này trong vòng lặp tracking-by-detection: predict → cost
Mahalanobis có gate → gán → update → vòng đời. Chạy test từng TODO: ``python -m pytest -q tests -k todo1``.

Quy ước
* Trạng thái mỗi track (hệ world, m và m/s): ``x = [px, py, vx, vy]``.
* Phép đo LiDAR (đã đổi sang hệ world): ``z = [px, py]``, nên ``H = [[1,0,0,0],[0,1,0,0]]``.
* Cost càng nhỏ càng giống; ``INF_COST`` = bị gate loại.
"""
from __future__ import annotations

import numpy as np

INF_COST = 1e6
H_POS = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]])

__all__ = ["kf_predict", "kf_update", "mahalanobis_cost", "associate", "lifecycle_step", "two_stage_associate",
           "nis_check", "CHI2_95", "oru_reupdate", "INF_COST", "H_POS"]


# ----------------------------------------------------------------------------- TODO 1
def kf_predict(x, P, dt, sigma_a):
    """Bước predict với mô hình vận tốc không đổi (CV), số chiều bất kỳ.

    Trạng thái ``x = [p (n), v (n)]``. ``p' = p + v dt``, ``v' = v`` cộng một gia tốc trắng
    chưa biết, độ lệch chuẩn ``sigma_a`` mỗi trục (discrete white-noise acceleration):

    * ``F = [[I, dt I], [0, I]]``
    * ``G = [[dt^2/2 I], [dt I]]`` (2n x n), ``Q = G diag(sigma_a^2) G^T``
    * ``x' = F x``, ``P' = F P F^T + Q``

    Args:
        x: (2n,). P: (2n, 2n). dt: s. sigma_a: số hoặc (n,) (m/s^2).

    Returns:
        ``(x_pred, P_pred)`` (mảng mới, không sửa đầu vào).
    """
    x = np.asarray(x, dtype=float)
    P = np.asarray(P, dtype=float)
    n = x.shape[0] // 2
    dt = float(dt)

    # sigma_a -> vector (n,)
    sa = np.asarray(sigma_a, dtype=float)
    if sa.ndim == 0:
        sa = np.full(n, float(sa))
    sa2 = sa ** 2

    # F = [[I, dt I], [0, I]]
    F = np.eye(2 * n)
    F[:n, n:] = dt * np.eye(n)

    # G = [[(dt^2/2) I], [dt I]]  shape (2n, n)
    G = np.zeros((2 * n, n))
    G[:n, :] = 0.5 * dt * dt * np.eye(n)
    G[n:, :] = dt * np.eye(n)

    Q = G @ np.diag(sa2) @ G.T

    x_pred = F @ x
    P_pred = F @ P @ F.T + Q
    return x_pred, P_pred


# ----------------------------------------------------------------------------- TODO 2
def kf_update(x, P, z, R, H=H_POS):
    """Bước update: trộn dự đoán và phép đo theo độ bất định.

    * ``y = z - H x``, ``S = H P H^T + R``, ``K = P H^T S^-1``, ``x' = x + K y``
    * Joseph: ``P' = (I - K H) P (I - K H)^T + K R K^T``
    * ``NIS = y^T S^-1 y`` (bộ lọc trung thực: trung bình ≈ số chiều của z = 2)

    Returns:
        ``(x_new, P_new, nis)``.
    """
    x = np.asarray(x, dtype=float)
    P = np.asarray(P, dtype=float)
    z = np.asarray(z, dtype=float)
    R = np.asarray(R, dtype=float)
    H = np.asarray(H, dtype=float)

    y = z - H @ x                          # innovation
    S = H @ P @ H.T + R                    # innovation covariance
    S_inv = np.linalg.inv(S)
    K = P @ H.T @ S_inv                    # Kalman gain

    x_new = x + K @ y

    # Joseph form (numerically more stable)
    I = np.eye(x.shape[0])
    IKH = I - K @ H
    P_new = IKH @ P @ IKH.T + K @ R @ K.T

    nis = float(y.T @ S_inv @ y)
    return x_new, P_new, nis


# ----------------------------------------------------------------------------- TODO 3
def mahalanobis_cost(xs, Ps, zs, Rs, gate=9.21, H=H_POS):
    """Ma trận khoảng cách Mahalanobis bình phương ``d2[i, j] = y^T S^-1 y`` có gate χ².

    Với track ``i`` (dự đoán ``xs[i]``, ``Ps[i]``) và detection ``j`` (``zs[j]``, ``Rs[j]``):
    ``y = z_j - H x_i``, ``S = H P_i H^T + R_j``. Cặp có ``d2 > gate`` nhận ``INF_COST``.
    ``gate = 9.21`` là phân vị 99 % của χ² 2 bậc tự do.

    Args:
        xs: (T, 4). Ps: (T, 4, 4). zs: (D, 2). Rs: (D, 2, 2).

    Returns:
        (T, D) cost.
    """
    xs = np.asarray(xs, dtype=float)
    Ps = np.asarray(Ps, dtype=float)
    zs = np.asarray(zs, dtype=float)
    Rs = np.asarray(Rs, dtype=float)
    H = np.asarray(H, dtype=float)

    T = xs.shape[0]
    D = zs.shape[0]
    cost = np.full((T, D), INF_COST, dtype=float)

    for i in range(T):
        Hx = H @ xs[i]                      # predicted measurement
        HPHt = H @ Ps[i] @ H.T
        for j in range(D):
            y = zs[j] - Hx
            S = HPHt + Rs[j]
            # d² = y^T S^{-1} y
            try:
                d2 = float(y.T @ np.linalg.solve(S, y))
            except np.linalg.LinAlgError:
                d2 = INF_COST
            if d2 <= gate:
                cost[i, j] = d2
    return cost

# ----------------------------------------------------------------------------- TODO 4
def associate(cost, method="hungarian", max_cost=INF_COST / 2):
    """Gán track ↔ detection một-một từ ma trận cost.

    * ``"hungarian"``: trong các cặp qua gate, ghép **được nhiều cặp nhất**, rồi tổng cost nhỏ nhất.
      Thay mọi ô ``> max_cost`` bằng ``INF_COST`` *trước* khi gọi linear_sum_assignment,
      rồi bỏ các cặp vẫn ``> max_cost``.
    * ``"greedy"``: lặp lấy cặp còn lại có cost nhỏ nhất, ghép, bỏ hàng và cột của nó.
    * Cặp có ``cost > max_cost`` không bao giờ được ghép.

    Returns:
        ``(matches, unmatched_rows, unmatched_cols)``; ``matches`` là list ``(row, col)`` tăng
        dần theo ``row``; hai list còn lại tăng dần.
    """
    from day23_common.assign import linear_sum_assignment

    cost = np.asarray(cost, dtype=float)
    T, D = cost.shape

    if T == 0 or D == 0:
        return [], list(range(T)), list(range(D))

    if method == "hungarian":
        # Thay cost > max_cost bằng INF_COST trước khi giải
        cost_work = cost.copy()
        cost_work[cost_work > max_cost] = INF_COST

        row_ind, col_ind = linear_sum_assignment(cost_work)

        matches = []
        matched_rows = set()
        matched_cols = set()
        for r, c in zip(row_ind, col_ind):
            if cost_work[r, c] <= max_cost:   # chỉ giữ cặp hợp lệ
                matches.append((int(r), int(c)))
                matched_rows.add(int(r))
                matched_cols.add(int(c))

        matches.sort(key=lambda x: x[0])
        unmatched_rows = sorted(set(range(T)) - matched_rows)
        unmatched_cols = sorted(set(range(D)) - matched_cols)
        return matches, unmatched_rows, unmatched_cols

    elif method == "greedy":
        # Sao chép để đánh dấu đã dùng
        cost_work = cost.copy()
        matches = []
        used_rows = set()
        used_cols = set()

        while True:
            # Tìm cặp còn lại có cost nhỏ nhất và <= max_cost
            min_val = INF_COST
            best = None
            for i in range(T):
                if i in used_rows:
                    continue
                for j in range(D):
                    if j in used_cols:
                        continue
                    if cost_work[i, j] < min_val and cost_work[i, j] <= max_cost:
                        min_val = cost_work[i, j]
                        best = (i, j)
            if best is None:
                break
            r, c = best
            matches.append((r, c))
            used_rows.add(r)
            used_cols.add(c)

        matches.sort(key=lambda x: x[0])
        unmatched_rows = sorted(set(range(T)) - used_rows)
        unmatched_cols = sorted(set(range(D)) - used_cols)
        return matches, unmatched_rows, unmatched_cols

    else:
        raise ValueError(f"Unknown method: {method}")

# ----------------------------------------------------------------------------- TODO 5
def lifecycle_step(track, matched, n_init=3, max_age=10):
    """Cập nhật vòng đời một track sau một khung (sửa tại chỗ, trả lại ``track``).

    ``state`` ∈ {"tentative", "confirmed", "deleted"}; ``hits``; ``time_since_update``.

    * Được ghép: ``hits += 1``, ``time_since_update = 0``; "tentative" đủ ``n_init`` lần → "confirmed".
    * Không được ghép: ``time_since_update += 1``; "tentative" bị xoá ngay;
      "confirmed" bị xoá khi ``time_since_update > max_age``.
    """
    if matched:
        track["hits"] += 1
        track["time_since_update"] = 0
        if track["state"] == "tentative" and track["hits"] >= n_init:
            track["state"] = "confirmed"
    else:
        track["time_since_update"] += 1
        if track["state"] == "tentative":
            track["state"] = "deleted"
        elif track["state"] == "confirmed" and track["time_since_update"] > max_age:
            track["state"] = "deleted"
    return track


# ----------------------------------------------------------------------------- TODO 6
def two_stage_associate(cost_fn, track_idx, det_scores, high=0.5, low=0.1, method="hungarian",
                        gate_1=9.21, gate_2=5.99):
    """Ghép hai tầng kiểu ByteTrack.

    1. Mọi track trong ``track_idx`` với detection ``score >= high`` (gate ``gate_1``).
    2. Track còn lại với detection ``low <= score < high`` (gate chặt hơn ``gate_2``).
    3. Detection điểm thấp không được ghép thì bỏ.

    Args:
        cost_fn: ``cost_fn(tracks: list[int], dets: list[int]) -> (len(tracks), len(dets))``.

    Returns:
        ``(matches, unmatched_tracks, unmatched_high_dets)`` theo chỉ số gốc.
    """
    track_idx = list(track_idx)
    det_scores = np.asarray(det_scores, dtype=float)
    n_dets = len(det_scores)

    # Phân loại detection
    high_dets = [j for j in range(n_dets) if det_scores[j] >= high]
    low_dets  = [j for j in range(n_dets) if low <= det_scores[j] < high]

    matches = []
    unmatched_tracks = list(track_idx)
    unmatched_high = list(high_dets)

    # ----- Stage 1: high-score detections -----
    if unmatched_tracks and high_dets:
        cost1 = cost_fn(unmatched_tracks, high_dets)
        # Áp gate_1: cost > gate_1 coi như INF
        cost1 = np.asarray(cost1, dtype=float)
        cost1[cost1 > gate_1] = INF_COST

        m1, u_tr, u_hi = associate(cost1, method=method, max_cost=gate_1)
        # map lại chỉ số gốc
        for r, c in m1:
            matches.append((unmatched_tracks[r], high_dets[c]))
        unmatched_tracks = [unmatched_tracks[i] for i in u_tr]
        unmatched_high   = [high_dets[j] for j in u_hi]

    # ----- Stage 2: remaining tracks + low-score detections -----
    if unmatched_tracks and low_dets:
        cost2 = cost_fn(unmatched_tracks, low_dets)
        cost2 = np.asarray(cost2, dtype=float)
        cost2[cost2 > gate_2] = INF_COST

        m2, u_tr2, _ = associate(cost2, method=method, max_cost=gate_2)
        for r, c in m2:
            matches.append((unmatched_tracks[r], low_dets[c]))
        unmatched_tracks = [unmatched_tracks[i] for i in u_tr2]

    matches.sort(key=lambda x: x[0])
    unmatched_tracks = sorted(unmatched_tracks)
    unmatched_high = sorted(unmatched_high)
    return matches, unmatched_tracks, unmatched_high


# ----------------------------------------------------------------------------- TODO 7
CHI2_95 = {1: (0.000982, 5.024), 2: (0.0506, 7.378), 3: (0.216, 9.348), 4: (0.484, 11.143)}
"""Hai đầu của khoảng 95 % (phân vị 2.5 % và 97.5 %) của χ² theo số bậc tự do (given)."""


def nis_check(nis, dof=2):
    """Bộ lọc có nhất quán không? Tóm tắt các giá trị NIS của mọi lần update.

    Returns:
        dict ``mean``, ``frac_in_95``, ``verdict``:
        - ``"overconfident"`` nếu mean > 1.2 * dof
        - ``"underconfident"`` nếu mean < 0.8 * dof
        - ``"consistent"`` còn lại
        - ``"no data"`` nếu mảng rỗng
    """
    nis = np.asarray(nis, dtype=float).ravel()
    if nis.size == 0:
        return {"mean": float("nan"), "frac_in_95": float("nan"), "verdict": "no data"}

    mean = float(np.mean(nis))
    lo, hi = CHI2_95[dof]
    frac_in_95 = float(np.mean((nis >= lo) & (nis <= hi)))

    if mean > 1.2 * dof:
        verdict = "overconfident"
    elif mean < 0.8 * dof:
        verdict = "underconfident"
    else:
        verdict = "consistent"

    return {"mean": mean, "frac_in_95": frac_in_95, "verdict": verdict}


# ============================================================================= BONUS (không bắt buộc)
def oru_reupdate(x_last, P_last, z_last, z_new, gap, dt, sigma_a, R, H=H_POS):
    """BONUS · Observation-centric re-update (OC-SORT): sửa trạng thái sau một quãng bị che.

    Track mất phép đo ``gap`` bước. ORU quay lại trạng thái sau lần update cuối
    (``x_last``, ``P_last``) và chạy lại ``gap`` bước, mỗi bước predict rồi update
    với phép đo ảo nằm trên đoạn thẳng từ ``z_last`` tới ``z_new``.

    Returns:
        ``(x, P)`` sau bước cuối.
    """
    x = np.asarray(x_last, dtype=float).copy()
    P = np.asarray(P_last, dtype=float).copy()
    z_last = np.asarray(z_last, dtype=float)
    z_new  = np.asarray(z_new, dtype=float)
    R = np.asarray(R, dtype=float)

    if gap <= 0:
        return x, P

    for i in range(1, gap + 1):
        # predict
        x, P = kf_predict(x, P, dt, sigma_a)
        # virtual measurement
        alpha = i / gap
        z_i = z_last + (z_new - z_last) * alpha
        # update
        x, P, _ = kf_update(x, P, z_i, R, H=H)

    return x, P