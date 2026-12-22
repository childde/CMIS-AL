import numpy as np
import torch
import torch.nn.functional as F

def minmax_normalize_map(data):
    data = data.astype(np.float32)
    dmin, dmax = float(np.min(data)), float(np.max(data))
    return (data - dmin) / (dmax - dmin + 1e-8)


def compute_structure_map(hsi, sar):
    hsi_mean = np.mean(hsi, axis=2)
    sar_mean = np.mean(sar, axis=2)
    hsi_gy, hsi_gx = np.gradient(hsi_mean)
    sar_gy, sar_gx = np.gradient(sar_mean)
    hsi_grad = np.sqrt(hsi_gx ** 2 + hsi_gy ** 2)
    sar_grad = np.sqrt(sar_gx ** 2 + sar_gy ** 2)
    return minmax_normalize_map(0.5 * minmax_normalize_map(hsi_grad) + 0.5 * minmax_normalize_map(sar_grad))


def make_active_learning_split(train_gt, test_gt, gt, seed=0, pool_ratio=0.3, pool_per_class=0,
                               protocol='disjoint'):
    if protocol == 'legacy_test_pool':
        labeled_points = np.argwhere(train_gt > 0)
        pool_points = np.argwhere(test_gt > 0)
        eval_points = np.argwhere(test_gt > 0)
        return labeled_points, pool_points, eval_points

    if protocol != 'disjoint':
        raise ValueError(f'Unknown active-learning split protocol: {protocol}')
    if not 0.0 <= float(pool_ratio) < 1.0:
        raise ValueError('pool_ratio must be in [0, 1) for the disjoint protocol')
    if int(pool_per_class) < 0:
        raise ValueError('pool_per_class must be non-negative')

    rng = np.random.RandomState(seed)
    labeled_points = np.argwhere(train_gt > 0)
    pool_parts, eval_parts = [], []
    num_classes = int(gt.max())
    for cls in range(1, num_classes + 1):
        cls_points = np.argwhere(test_gt == cls)
        if len(cls_points) == 0:
            continue
        order = rng.permutation(len(cls_points))
        cls_points = cls_points[order]
        if pool_per_class > 0:
            n_pool = min(int(pool_per_class), max(len(cls_points) - 1, 0))
        else:
            n_pool = int(round(len(cls_points) * float(pool_ratio)))
            n_pool = min(max(n_pool, 1), max(len(cls_points) - 1, 0))
        if n_pool > 0:
            pool_parts.append(cls_points[:n_pool])
        if n_pool < len(cls_points):
            eval_parts.append(cls_points[n_pool:])
    pool_points = np.concatenate(pool_parts, axis=0) if pool_parts else np.empty((0, 2), dtype=np.int64)
    eval_points = np.concatenate(eval_parts, axis=0) if eval_parts else np.empty((0, 2), dtype=np.int64)
    return labeled_points, pool_points, eval_points


def _forward_logits(model, hsi, sar):
    """Accept common multimodal model outputs: logits or (logits, ...)."""
    output = model(hsi, sar)
    return output[0] if isinstance(output, (tuple, list)) else output


def active_scores(model, loader, device, disagreement_weight=0.5):
    model.eval()
    all_positions, all_scores, all_entropy, all_disagreement, all_pred = [], [], [], [], []
    with torch.no_grad():
        for hsi, sar, _, local_idx in loader:
            hsi, sar = hsi.to(device), sar.to(device)
            logits = _forward_logits(model, hsi, sar)
            prob = F.softmax(logits, dim=1)
            entropy = -torch.sum(prob * torch.log(prob + 1e-8), dim=1)

            hsi_logits = _forward_logits(model, hsi, torch.zeros_like(sar))
            sar_logits = _forward_logits(model, torch.zeros_like(hsi), sar)
            hsi_prob = F.softmax(hsi_logits, dim=1)
            sar_prob = F.softmax(sar_logits, dim=1)
            mix_prob = 0.5 * (hsi_prob + sar_prob)
            js_hsi = torch.sum(hsi_prob * (torch.log(hsi_prob + 1e-8) - torch.log(mix_prob + 1e-8)), dim=1)
            js_sar = torch.sum(sar_prob * (torch.log(sar_prob + 1e-8) - torch.log(mix_prob + 1e-8)), dim=1)
            disagreement = 0.5 * (js_hsi + js_sar)

            score = entropy + disagreement_weight * disagreement
            all_positions.extend(local_idx.detach().cpu().numpy().tolist())
            all_scores.extend(score.detach().cpu().numpy().tolist())
            all_entropy.extend(entropy.detach().cpu().numpy().tolist())
            all_disagreement.extend(disagreement.detach().cpu().numpy().tolist())
            all_pred.extend(torch.argmax(prob, dim=1).detach().cpu().numpy().tolist())
    return (
        np.asarray(all_positions, dtype=np.int64),
        np.asarray(all_scores, dtype=np.float32),
        np.asarray(all_entropy, dtype=np.float32),
        np.asarray(all_disagreement, dtype=np.float32),
        np.asarray(all_pred, dtype=np.int64),
    )


def class_balance_weights(pred_classes, labeled_labels, num_classes, balance_weight=0.5):
    counts = np.bincount(np.asarray(labeled_labels, dtype=np.int64), minlength=num_classes).astype(np.float32)
    mean_count = float(np.mean(counts[counts > 0])) if np.any(counts > 0) else 1.0
    class_weights = np.power(mean_count / (counts + 1.0), balance_weight)
    class_weights = np.clip(class_weights, 0.5, 3.0)
    return class_weights[np.asarray(pred_classes, dtype=np.int64)], class_weights


def spatial_greedy_select(candidate_order, unlabeled_points, budget, spatial_radius=3):
    if spatial_radius <= 0:
        return np.asarray(candidate_order[:budget], dtype=np.int64)
    selected = []
    selected_points = []
    radius2 = float(spatial_radius * spatial_radius)
    for idx in candidate_order:
        point = unlabeled_points[idx].astype(np.float32)
        if not selected_points:
            selected.append(idx)
            selected_points.append(point)
        else:
            prev = np.asarray(selected_points, dtype=np.float32)
            dist2 = np.sum((prev - point) ** 2, axis=1)
            if np.min(dist2) >= radius2:
                selected.append(idx)
                selected_points.append(point)
        if len(selected) >= budget:
            break
    if len(selected) < budget:
        selected_set = set(selected)
        for idx in candidate_order:
            if idx not in selected_set:
                selected.append(idx)
                selected_set.add(idx)
            if len(selected) >= budget:
                break
    return np.asarray(selected, dtype=np.int64)


def quota_spatial_select(candidate_indices, weighted_score, unlabeled_points, quota, spatial_radius):
    if quota <= 0 or len(candidate_indices) == 0:
        return []
    ordered = np.asarray(candidate_indices, dtype=np.int64)[np.argsort(weighted_score[candidate_indices])[::-1]].tolist()
    return spatial_greedy_select(ordered, unlabeled_points, min(quota, len(ordered)), spatial_radius=spatial_radius).tolist()


def select_active_batch_quota(unlabeled_positions, score, budget, pred_classes, labeled_labels, num_classes,
                              unlabeled_points, balance_weight=0.5, spatial_radius=3,
                              min_quota_ratio=0.35):
    budget = min(budget, len(unlabeled_positions))
    if budget <= 0:
        return np.array([], dtype=np.int64), np.array([], dtype=np.float32), np.ones(num_classes, dtype=np.float32), []
    balance_scores, class_weights = class_balance_weights(pred_classes, labeled_labels, num_classes, balance_weight)
    weighted_score = score * balance_scores
    counts = np.bincount(np.asarray(labeled_labels, dtype=np.int64), minlength=num_classes).astype(np.float32)
    inv_counts = 1.0 / np.sqrt(counts + 1.0)
    pred_available = np.bincount(np.asarray(pred_classes, dtype=np.int64), minlength=num_classes)
    inv_counts[pred_available == 0] = 0.0
    quota_budget = int(round(budget * min_quota_ratio))
    quota = np.zeros(num_classes, dtype=np.int64)
    if quota_budget > 0 and np.sum(inv_counts) > 0:
        raw_quota = quota_budget * inv_counts / np.sum(inv_counts)
        quota = np.floor(raw_quota).astype(np.int64)
        for cls in np.argsort(raw_quota - quota)[::-1]:
            if int(np.sum(quota)) >= quota_budget:
                break
            if pred_available[cls] > quota[cls]:
                quota[cls] += 1
        quota = np.minimum(quota, pred_available)

    selected = []
    selected_set = set()
    for cls in np.argsort(class_weights)[::-1]:
        cls_candidates = np.where(pred_classes == cls)[0]
        cls_selected = quota_spatial_select(cls_candidates, weighted_score, unlabeled_points, int(quota[cls]), spatial_radius)
        for idx in cls_selected:
            if idx not in selected_set:
                selected.append(idx)
                selected_set.add(idx)

    global_order = np.argsort(weighted_score)[::-1].tolist()
    remaining_order = [idx for idx in global_order if idx not in selected_set]
    fill_selected = spatial_greedy_select(remaining_order, unlabeled_points, budget - len(selected), spatial_radius=spatial_radius).tolist()
    for idx in fill_selected:
        if idx not in selected_set:
            selected.append(idx)
            selected_set.add(idx)
        if len(selected) >= budget:
            break
    if len(selected) < budget:
        for idx in remaining_order:
            if idx not in selected_set:
                selected.append(idx)
                selected_set.add(idx)
            if len(selected) >= budget:
                break
    selected_idx = np.asarray(selected[:budget], dtype=np.int64)
    return unlabeled_positions[selected_idx], score[selected_idx], class_weights, quota.tolist()

