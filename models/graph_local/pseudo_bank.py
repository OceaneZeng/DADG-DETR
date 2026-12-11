"""Persistent per-image pseudo-unknown boxes for the G1-6-2 Task 1 diagnostic.

Pseudo boxes are mined from the current queries at every step. Their supply
shrinks late in training (about 2.8 per image near epoch 10 and 0.9-1.7 after
epoch 29 in G1-5-M). The bank keeps the best boxes of earlier epochs in the
original image frame, so random flips and crops cannot invalidate them, and
replays them as extra unknown supervision. Disabled unless ``--g1-6-bank``.

``view_affine`` is ``[px, qx, py, qy]`` and maps original normalized
coordinates to the current view per axis: ``u_view = p * u_orig + q``. A
negative ``p`` records a horizontal flip.
"""
import torch

from util.box_ops import box_cxcywh_to_xyxy, box_iou

IDENTITY_VIEW = (1., 0., 1., 0.)
MIN_SIZE = .005
MAX_AREA = .85


def compose_flip(affine):
    px, qx, py, qy = affine.tolist()
    return affine.new_tensor([-px, 1. - qx, py, qy])


def compose_crop(affine, size, region):
    """Crop ``region=(top, left, height, width)`` of an image of ``size=(H, W)``."""
    px, qx, py, qy = affine.tolist()
    top, left, height, width = region
    full_h, full_w = size
    return affine.new_tensor([px * full_w / width, (qx * full_w - left) / width,
                              py * full_h / height, (qy * full_h - top) / height])


def _axis_to_original(values, p, q):
    return (values - q) / p


def to_original(view_xyxy, affine):
    """View-frame normalized xyxy boxes to the original frame, clamped to [0, 1]."""
    px, qx, py, qy = [float(v) for v in affine]
    x = _axis_to_original(view_xyxy[:, [0, 2]], px, qx)
    y = _axis_to_original(view_xyxy[:, [1, 3]], py, qy)
    boxes = torch.stack([x.min(1).values, y.min(1).values, x.max(1).values, y.max(1).values], 1)
    return boxes.clamp(0, 1)


def to_view(original_xyxy, affine, min_visible=.5):
    """Original-frame boxes to the view. Returns clipped boxes and a keep mask."""
    px, qx, py, qy = [float(v) for v in affine]
    x = original_xyxy[:, [0, 2]] * px + qx
    y = original_xyxy[:, [1, 3]] * py + qy
    boxes = torch.stack([x.min(1).values, y.min(1).values, x.max(1).values, y.max(1).values], 1)
    full = ((boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])).clamp_min(1e-12)
    clipped = boxes.clamp(0, 1)
    size = clipped[:, 2:] - clipped[:, :2]
    visible = size.clamp_min(0).prod(1) / full
    keep = (visible >= min_visible) & (size > MIN_SIZE).all(1)
    return clipped, keep


def is_cropped(affine):
    return abs(abs(float(affine[0])) - 1.) > 1e-6 or abs(abs(float(affine[2])) - 1.) > 1e-6


class PersistentPseudoBank:
    def __init__(self, capacity=5, merge_iou=.7, decay=.98, known_iou=.3, match_iou=.5, floor=1e-3):
        if capacity < 1 or not 0 < merge_iou < 1 or not 0 < decay <= 1 or not 0 < match_iou < 1:
            raise ValueError('Invalid persistent pseudo bank settings')
        self.capacity, self.merge_iou, self.decay = int(capacity), float(merge_iou), float(decay)
        self.known_iou, self.match_iou, self.floor = float(known_iou), float(match_iou), float(floor)
        self.entries = {}

    def __len__(self):
        return len(self.entries)

    def settings(self):
        return dict(capacity=self.capacity, merge_iou=self.merge_iou, decay=self.decay,
                    known_iou=self.known_iou, match_iou=self.match_iou)

    def read(self, image_id, epoch):
        row = self.entries.get(int(image_id))
        if row is None:
            return torch.zeros(0, 4), torch.zeros(0)
        scores = row['scores'] * self.decay ** (epoch - row['epochs']).clamp_min(0).float()
        keep = scores > self.floor
        return row['boxes'][keep], scores[keep]

    def write(self, image_id, boxes, scores, epoch):
        """Merge new original-frame xyxy boxes with decayed stored boxes."""
        old_boxes, old_scores = self.read(image_id, epoch)
        boxes = torch.cat([old_boxes, boxes.detach().float().cpu()])
        scores = torch.cat([old_scores, scores.detach().float().cpu()])
        if not len(boxes):
            return 0
        order = scores.argsort(descending=True)
        boxes, scores = boxes[order], scores[order]
        kept = []
        for index in range(len(boxes)):
            if len(kept) >= self.capacity:
                break
            if kept and box_iou(boxes[index:index + 1], boxes[kept])[0].max() > self.merge_iou:
                continue
            kept.append(index)
        kept = torch.tensor(kept, dtype=torch.long)
        self.entries[int(image_id)] = dict(boxes=boxes[kept].clone(), scores=scores[kept].clone(),
                                           epochs=torch.full((len(kept),), int(epoch), dtype=torch.long))
        return len(kept)

    def state_dict(self):
        return dict(settings=self.settings(), entries={k: dict(v) for k, v in self.entries.items()})

    def load_state_dict(self, state):
        if state['settings'] != self.settings():
            raise ValueError('Persistent pseudo bank settings changed within the chain')
        self.entries = {int(k): {name: value.clone() for name, value in v.items()}
                        for k, v in state['entries'].items()}


def valid_query_boxes(boxes_cxcywh):
    size = boxes_cxcywh[:, 2:]
    return (torch.isfinite(boxes_cxcywh).all(-1) & (size > MIN_SIZE).all(-1) & (size.prod(-1) < MAX_AREA))


@torch.no_grad()
def inject(bank, image_id, epoch, affine, pred_boxes, gt_boxes, blocked, matched):
    """Choose query slots that replay stored boxes in the current view.

    pred_boxes: (Q, 4) cxcywh; gt_boxes: (G, 4) cxcywh of released objects;
    blocked: (Q,) queries that are already positive or pseudo; matched: (Q,)
    queries with a valid cross-view match. Returns ``[(query, score), ...]``.
    """
    stored, scores = bank.read(image_id, epoch)
    if not len(stored):
        return []
    view, visible = to_view(stored, affine)
    view, scores = view[visible], scores[visible]
    if not len(view):
        return []
    queries = box_cxcywh_to_xyxy(pred_boxes.float().cpu())
    eligible = valid_query_boxes(pred_boxes.float().cpu()) & ~blocked.cpu() & matched.cpu()
    if len(gt_boxes):
        gt = box_cxcywh_to_xyxy(gt_boxes.float().cpu())
        eligible &= box_iou(queries, gt)[0].amax(-1) <= bank.known_iou
        known_overlap = box_iou(view, gt)[0].amax(-1) > bank.known_iou
        view, scores = view[~known_overlap], scores[~known_overlap]
        if not len(view):
            return []
    overlaps = box_iou(view, queries)[0]
    overlaps[:, ~eligible] = -1.
    used, chosen = set(), []
    for row in scores.argsort(descending=True).tolist():
        order = overlaps[row].argsort(descending=True).tolist()
        for query in order:
            if overlaps[row, query] <= bank.match_iou:
                break
            if query not in used:
                used.add(query)
                chosen.append((query, float(scores[row])))
                break
    return chosen


@torch.no_grad()
def record(bank, image_id, epoch, affine, pred_boxes, queries, weights):
    """Store mined pseudo boxes in the original frame; skip crop-truncated ones."""
    if not len(queries):
        return 0
    boxes = pred_boxes[queries].float().cpu()
    view = box_cxcywh_to_xyxy(boxes)
    keep = valid_query_boxes(boxes)
    if is_cropped(affine):
        keep &= ((view[:, :2] > .005).all(1) & (view[:, 2:] < .995).all(1))
    if not keep.any():
        return 0
    return bank.write(image_id, to_original(view[keep], affine), weights[queries].float().cpu()[keep], epoch)
