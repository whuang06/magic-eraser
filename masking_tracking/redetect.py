from masking_tracking.grounding import box_iou, mask_to_box


def nearest(dets, box):
    if box is None:
        return dets[0]
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    dist = lambda d: ((d["box"][0] + d["box"][2]) / 2 - cx) ** 2 + ((d["box"][1] + d["box"][3]) / 2 - cy) ** 2
    return max(dets, key=lambda d: (box_iou(box, d["box"]), -dist(d)))


def corrections(masks, keyframes, anchor_box=None, min_score=0.35, min_area_frac=0.001, match_iou=0.3,
                match_all_candidates=False, **_):
    """I4: re-seed keyframes where the track is lost or on no detection (I4b: confirm against all candidates)."""
    out = []
    for k_str, cands in sorted(keyframes.items(), key=lambda kv: int(kv[0])):
        k = int(k_str)
        dets = [c for c in cands if c["score"] >= min_score]
        if not dets:
            continue
        m = masks[k]
        confirm = cands if match_all_candidates else dets
        if m.mean() < min_area_frac:
            reason = "lost"
        elif max(box_iou(mask_to_box(m), d["box"]) for d in confirm) < match_iou:
            reason = "drifted"
        else:
            anchor_box = max(confirm, key=lambda d: box_iou(mask_to_box(m), d["box"]))["box"]
            continue
        best = nearest(dets, anchor_box)
        anchor_box = best["box"]
        out.append({"frame": k, "box": best["box"], "score": best["score"], "reason": reason})
    return out
